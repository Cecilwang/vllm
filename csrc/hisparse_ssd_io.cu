// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// GPU-submitted O_DIRECT file reads into pinned host memory for the HiSparse
// SSD tier (vllm/v1/hisparse/ssd.py).
//
// A one-CTA kernel reserves positions in a ring in host-mapped memory, writes
// its requests there and stamps each entry with its position. A CPU thread
// takes the entries in position order and serves them, either itself with
// Linux AIO (io_mode 1: no thread hand-off) or through a pool of threads that
// call pread/pwrite (io_mode 0). Each request names a completion slot; a
// second kernel waits until the slot's completed count reaches the count
// submitted to it. Both are fixed-argument launches that read the request
// count from device memory, so they can be captured in a CUDA graph.
//
// The design follows SGLang's HiSparse SSD tier (sgl-project/sglang#57639,
// ssd_io.cu), with these changes: positions are reserved with a device atomic
// and published per entry, so kernels on several streams can submit at once;
// completions are counted per slot, so a layer waits only for its own reads;
// submit and wait are separate launches, so other copies run while the reads
// are in flight; and the AIO mode serves every read from the polling thread.
//
// Tracing (trace_entries > 0) records, per request, the GPU time it was
// stamped (globaltimer), and the host times (CLOCK_REALTIME) it was taken off
// the ring, submitted and completed; the wait kernel records when it started
// and when it saw the slot complete. hisparse_ssd_clock + hsd_clock_watch
// measure the offset between the two clocks.
//
// The engine's lifecycle is a C ABI (hsd_*) for ctypes. With cuda_mapped = 0
// the ring is ordinary host memory and hsd_submit_host / hsd_wait_host drive
// it from the CPU, which lets tests run the engine without a GPU.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <mutex>
#include <string>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>

#ifndef HISPARSE_SSD_NO_TORCH
  #include "torch_utils.h"

  #include <torch/csrc/stable/library.h>
  #include <torch/csrc/stable/ops.h>
  #include <torch/csrc/stable/tensor.h>
#endif

namespace hisparse_ssd {

constexpr uint32_t kRingCapacity = 16384;
constexpr uint32_t kNumSlots = 512;
// AIO requests in flight, and per io_submit call.
constexpr uint32_t kAioDepth = 1024;
constexpr uint32_t kAioBatch = 64;
// While AIO reads are in flight and no entry is waiting, io_mode 1 sleeps in
// io_getevents this long at most (a completion ends the sleep at once).
constexpr long kAioBlockNs = 20000;
constexpr uint8_t kOpWrite = 1;
// Far longer than a healthy drive takes for one request.
constexpr unsigned long long kStallNs = 5ull * 1000 * 1000 * 1000;
constexpr auto kPollSleep = std::chrono::microseconds(20);

enum IoMode : int {
  kIoThreads = 0,
  kIoAio = 1,
  // AIO that spins instead of sleeping while reads are in flight (for
  // experiments: in a VM a vCPU that spins while its own reads are in flight
  // made them several times slower in G1 r2).
  kIoAioSpin = 2,
};

// Sticky error codes; mirrored by SSD_IO_ERRORS in vllm/v1/hisparse/ssd_io.py.
enum ErrorCode : uint32_t {
  kOk = 0,
  kIoFailed = 1,
  kBadAddress = 2,
  kBadFile = 3,
  kStalled = 4,
  kRingFull = 5,
};

// One request: three int64 words in the request tensors,
// [file offset, host address, len | op << 48 | file index << 56].
struct IoReq {
  uint64_t file_off;
  uint64_t host_addr;
  uint32_t len;
  uint16_t slot;
  uint8_t op;
  uint8_t file_idx;
};
static_assert(sizeof(IoReq) == 24);

struct RingEntry {
  IoReq req;
  // GPU globaltimer (or host CLOCK_REALTIME for hsd_submit_host) at stamping.
  uint64_t stamp_ns;
  // position + 1 once the entry is written; the poller checks it.
  volatile uint64_t seq;
};
static_assert(sizeof(RingEntry) == 40);

// Shared by the GPU (through a host-mapped device pointer) and the CPU.
struct alignas(64) RingShared {
  volatile uint64_t consumed;  // CPU -> GPU: entries taken off the ring
  uint64_t pad0[7];
  volatile uint32_t error;  // sticky ErrorCode
  uint32_t pad1[15];
  volatile uint64_t clock_probe;  // GPU -> CPU: globaltimer for the offset
  uint64_t pad2[7];
  volatile uint64_t done[kNumSlots];  // CPU -> GPU: requests served per slot
  // GPU globaltimer when the last submit to each slot started, and when the
  // last wait on it started and finished.
  volatile uint64_t submit_begin_ns[kNumSlots];
  volatile uint64_t wait_begin_ns[kNumSlots];
  volatile uint64_t wait_end_ns[kNumSlots];
  RingEntry ring[kRingCapacity];
};

// One traced request (hsd_trace copies these as 8 int64 words).
struct TraceRecord {
  uint64_t pos;
  uint64_t stamp_ns;  // RingEntry::stamp_ns
  uint64_t take_ns;   // host: taken off the ring
  uint64_t start_ns;  // host: pread called or io_submit called
  uint64_t end_ns;    // host: pread returned or AIO completion reaped
  uint64_t slot;
  uint64_t len;
  int64_t result;  // ErrorCode, -1 while in flight
};
static_assert(sizeof(TraceRecord) == 64);

inline uint64_t host_now_ns() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

inline void cpu_relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

__device__ __forceinline__ unsigned long long global_timer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ IoReq decode_request(const int64_t* words,
                                                uint16_t slot) {
  IoReq req;
  req.file_off = static_cast<uint64_t>(words[0]);
  req.host_addr = static_cast<uint64_t>(words[1]);
  const uint64_t w2 = static_cast<uint64_t>(words[2]);
  req.len = static_cast<uint32_t>(w2 & 0xffffffffull);
  req.slot = slot;
  req.op = static_cast<uint8_t>((w2 >> 48) & 0xff);
  req.file_idx = static_cast<uint8_t>((w2 >> 56) & 0xff);
  return req;
}

// Copy reqs[:count] into the ring and count them against `slot`.
__global__ void hisparse_ssd_submit_kernel(
    const int64_t* __restrict__ reqs, const int32_t* __restrict__ count,
    int64_t max_count, unsigned long long* __restrict__ reserve,
    unsigned long long* __restrict__ expected, RingShared* shared,
    uint16_t slot) {
  __shared__ unsigned long long s_base;
  __shared__ uint32_t s_n;
  __shared__ bool s_ok;
  if (threadIdx.x == 0) {
    shared->submit_begin_ns[slot] = global_timer_ns();
    const int64_t n = min(static_cast<int64_t>(max(*count, 0)), max_count);
    s_n = static_cast<uint32_t>(n);
    s_base = n > 0 ? atomicAdd(reserve, static_cast<unsigned long long>(n)) : 0;
    if (n > 0) atomicAdd(expected + slot, static_cast<unsigned long long>(n));
    s_ok = shared->error == kOk;
  }
  __syncthreads();
  const uint32_t n = s_n;
  for (uint32_t start = 0; start < n && s_ok; start += kRingCapacity) {
    const uint32_t m = min(n - start, kRingCapacity);
    if (threadIdx.x == 0) {
      // Ring space: every earlier position, including other submitters',
      // must have been taken before these entries overwrite it.
      const unsigned long long end = s_base + start + m;
      unsigned long long since = global_timer_ns();
      unsigned long long seen = shared->consumed;
      while (end - seen > kRingCapacity) {
        __nanosleep(256);
        const unsigned long long now = shared->consumed;
        if (now != seen) {
          seen = now;
          since = global_timer_ns();
        } else if (global_timer_ns() - since > kStallNs ||
                   shared->error != kOk) {
          if (shared->error == kOk) shared->error = kRingFull;
          s_ok = false;
          break;
        }
      }
    }
    __syncthreads();
    if (!s_ok) break;
    for (uint32_t i = threadIdx.x; i < m; i += blockDim.x) {
      const unsigned long long pos = s_base + start + i;
      RingEntry* entry = &shared->ring[pos % kRingCapacity];
      entry->req =
          decode_request(reqs + 3 * static_cast<int64_t>(start + i), slot);
      entry->stamp_ns = global_timer_ns();
      // The payload before the stamp the poller waits for.
      __threadfence_system();
      entry->seq = pos + 1;
    }
    __syncthreads();
  }
}

// Wait until `slot` has served everything submitted to it.
__global__ void hisparse_ssd_wait_kernel(
    const unsigned long long* __restrict__ expected, RingShared* shared,
    uint16_t slot) {
  const unsigned long long target = expected[slot];
  unsigned long long since = global_timer_ns();
  shared->wait_begin_ns[slot] = since;
  unsigned long long seen = shared->done[slot];
  while (seen < target) {
    if (shared->error != kOk) return;
    __nanosleep(256);
    const unsigned long long now = shared->done[slot];
    if (now != seen) {
      seen = now;
      since = global_timer_ns();
    } else if (global_timer_ns() - since > kStallNs) {
      shared->error = kStalled;
      return;
    }
  }
  shared->wait_end_ns[slot] = global_timer_ns();
  // The completion count before this stream's later reads of the payload.
  __threadfence_system();
}

// Write the GPU clock where hsd_clock_watch can see it.
__global__ void hisparse_ssd_clock_kernel(RingShared* shared) {
  shared->clock_probe = global_timer_ns();
  __threadfence_system();
}

// Verify mode: compare each compact SSD entry's hot row (just gathered from
// staging) with its host row (the shadow copy). Adds the entries checked to
// stats[checked] and the rows that differ to stats[mismatch]. One warp per
// entry; rows are 16-byte multiples.
__global__ void hisparse_ssd_verify_kernel(
    const char* __restrict__ host_cache, const char* __restrict__ hot_cache,
    const int32_t* __restrict__ host_rows, const int32_t* __restrict__ dst_rows,
    const int32_t* __restrict__ counts, unsigned long long* __restrict__ stats,
    int64_t checked_index, int64_t mismatch_index, int64_t num_host_rows,
    int64_t num_hot_rows, int64_t row_bytes, int64_t hot_block_stride,
    int32_t hot_block_size, int32_t top_k, int32_t num_rows) {
  const int warps = blockDim.x / 32;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int col_start = blockIdx.y * warps + warp;
  const int col_stride = gridDim.y * warps;
  unsigned long long checked = 0;
  unsigned long long mismatched = 0;
  for (int row = blockIdx.x; row < num_rows; row += gridDim.x) {
    const int n = min(max(counts[row], 0), top_k);
    const int64_t base = static_cast<int64_t>(row) * top_k;
    for (int col = col_start; col < n; col += col_stride) {
      const int32_t g = host_rows[base + col];
      const int32_t d = dst_rows[base + col];
      bool differ = g < 0 || d < 0 || g >= num_host_rows || d >= num_hot_rows;
      if (!differ) {
        const uint4* a = reinterpret_cast<const uint4*>(
            host_cache + static_cast<int64_t>(g) * row_bytes);
        const uint4* b = reinterpret_cast<const uint4*>(
            hot_cache +
            static_cast<int64_t>(d / hot_block_size) * hot_block_stride +
            static_cast<int64_t>(d % hot_block_size) * row_bytes);
        for (int64_t i = lane; i < row_bytes / 16; i += 32) {
          const uint4 x = a[i];
          const uint4 y = b[i];
          differ |= x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w;
        }
      }
      differ = __any_sync(0xffffffffu, differ);
      checked += 1;
      mismatched += differ ? 1 : 0;
    }
  }
  if (lane == 0 && checked > 0) {
    atomicAdd(stats + checked_index, checked);
    if (mismatched > 0) atomicAdd(stats + mismatch_index, mismatched);
  }
}

struct Region {
  uint64_t base;
  uint64_t bytes;
};

class Engine {
 public:
  Engine(const std::vector<std::string>& paths, bool writable, int num_threads,
         bool cuda_mapped, int io_mode, int64_t poll_spin_us,
         int64_t trace_entries)
      : cuda_mapped_(cuda_mapped),
        io_mode_(io_mode),
        poll_spin_(std::chrono::microseconds(poll_spin_us)),
        trace_(static_cast<size_t>(trace_entries > 0 ? trace_entries : 0)) {
    if (io_mode != kIoThreads && io_mode != kIoAio && io_mode != kIoAioSpin) {
      error_text_ = "unknown io_mode " + std::to_string(io_mode);
      return;
    }
    for (const auto& path : paths) {
      const int fd =
          open(path.c_str(), (writable ? O_RDWR : O_RDONLY) | O_DIRECT);
      if (fd < 0) {
        error_text_ =
            "cannot open " + path + " with O_DIRECT: " + std::strerror(errno);
        return;
      }
      fds_.push_back(fd);
    }
    if (io_mode_ != kIoThreads && syscall(SYS_io_setup, kAioDepth, &aio_) < 0) {
      error_text_ = std::string("io_setup failed: ") + std::strerror(errno);
      aio_ = 0;
      return;
    }
    void* shared = nullptr;
    if (cuda_mapped_) {
      if (cudaHostAlloc(&shared, sizeof(RingShared),
                        cudaHostAllocMapped | cudaHostAllocPortable) !=
          cudaSuccess) {
        error_text_ = "cudaHostAlloc of the SSD ring failed";
        return;
      }
    } else {
      shared = std::aligned_alloc(64, sizeof(RingShared));
      if (shared == nullptr) {
        error_text_ = "allocating the SSD ring failed";
        return;
      }
    }
    shared_ = static_cast<RingShared*>(shared);
    std::memset(shared, 0, sizeof(RingShared));
    if (cuda_mapped_ &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&shared_dev_), shared,
                                 0) != cudaSuccess) {
      error_text_ = "cudaHostGetDevicePointer of the SSD ring failed";
      return;
    }
    if (io_mode_ != kIoThreads) {
      poller_ = std::thread([this] { aio_loop(); });
    } else {
      poller_ = std::thread([this] { poll_loop(); });
      for (int i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this] { work_loop(); });
      }
    }
  }

  ~Engine() {
    running_.store(false, std::memory_order_release);
    cv_.notify_all();
    if (poller_.joinable()) poller_.join();
    for (auto& worker : workers_) worker.join();
    if (aio_ != 0) syscall(SYS_io_destroy, aio_);
    for (int fd : fds_) close(fd);
    if (shared_ != nullptr) {
      if (cuda_mapped_) {
        cudaFreeHost(shared_);
      } else {
        std::free(shared_);
      }
    }
  }

  const std::string& error_text() const { return error_text_; }
  RingShared* shared() const { return shared_; }
  RingShared* shared_dev() const { return shared_dev_; }

  void add_region(uint64_t base, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(regions_mu_);
    regions_.push_back({base, bytes});
  }

  // CPU-side submit with the kernel's protocol (tests and debugging).
  uint32_t submit_host(const int64_t* words, uint32_t n, uint16_t slot) {
    const uint64_t base = host_reserve_.fetch_add(n);
    host_expected_[slot].fetch_add(n);
    for (uint32_t i = 0; i < n; ++i) {
      const uint64_t pos = base + i;
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::nanoseconds(kStallNs);
      while (pos + 1 - __atomic_load_n(&shared_->consumed, __ATOMIC_ACQUIRE) >
             kRingCapacity) {
        if (std::chrono::steady_clock::now() > deadline) return kRingFull;
        std::this_thread::yield();
      }
      RingEntry* entry = &shared_->ring[pos % kRingCapacity];
      const uint64_t w2 = static_cast<uint64_t>(words[3 * i + 2]);
      entry->req.file_off = static_cast<uint64_t>(words[3 * i]);
      entry->req.host_addr = static_cast<uint64_t>(words[3 * i + 1]);
      entry->req.len = static_cast<uint32_t>(w2 & 0xffffffffull);
      entry->req.slot = slot;
      entry->req.op = static_cast<uint8_t>((w2 >> 48) & 0xff);
      entry->req.file_idx = static_cast<uint8_t>((w2 >> 56) & 0xff);
      entry->stamp_ns = host_now_ns();
      __atomic_store_n(&entry->seq, pos + 1, __ATOMIC_RELEASE);
    }
    return kOk;
  }

  uint32_t wait_host(uint16_t slot, int64_t timeout_ms) {
    const uint64_t target = host_expected_[slot].load();
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    while (__atomic_load_n(&shared_->done[slot], __ATOMIC_ACQUIRE) < target) {
      if (shared_->error != kOk) return shared_->error;
      if (std::chrono::steady_clock::now() > deadline) return kStalled;
      cpu_relax();
    }
    return kOk;
  }

  // Copy the records of the last `max_records` taken positions, oldest first.
  int64_t copy_trace(int64_t* out, int64_t max_records) const {
    const uint64_t taken =
        __atomic_load_n(&shared_->consumed, __ATOMIC_ACQUIRE);
    const uint64_t keep = std::min<uint64_t>(
        {taken, static_cast<uint64_t>(trace_.size()),
         static_cast<uint64_t>(max_records > 0 ? max_records : 0)});
    for (uint64_t i = 0; i < keep; ++i) {
      const uint64_t pos = taken - keep + i;
      std::memcpy(out + 8 * i, &trace_[pos % trace_.size()],
                  sizeof(TraceRecord));
    }
    return static_cast<int64_t>(keep);
  }

  // Spin until the GPU writes clock_probe; return it and the host time.
  int clock_watch(int64_t timeout_ms, uint64_t* gpu_ns, uint64_t* host_ns) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(timeout_ms);
    uint64_t value;
    while ((value = __atomic_load_n(&shared_->clock_probe, __ATOMIC_ACQUIRE)) ==
           0) {
      if (std::chrono::steady_clock::now() > deadline) return 1;
    }
    *host_ns = host_now_ns();
    *gpu_ns = value;
    __atomic_store_n(&shared_->clock_probe, 0, __ATOMIC_RELEASE);
    return 0;
  }

 private:
  struct Taken {
    IoReq req;
    uint64_t pos;
  };

  TraceRecord* trace_at(uint64_t pos) {
    return trace_.empty() ? nullptr : &trace_[pos % trace_.size()];
  }

  // Take the next stamped entry, if any, and free its ring position.
  bool take(uint64_t& next, Taken& taken) {
    RingEntry* entry = &shared_->ring[next % kRingCapacity];
    if (__atomic_load_n(&entry->seq, __ATOMIC_ACQUIRE) != next + 1) {
      return false;
    }
    taken.req = entry->req;
    taken.pos = next;
    if (TraceRecord* t = trace_at(next)) {
      *t = TraceRecord{next, entry->stamp_ns, host_now_ns(), 0,
                       0,    taken.req.slot,  taken.req.len, -1};
    }
    ++next;
    __atomic_store_n(&shared_->consumed, next, __ATOMIC_RELEASE);
    return true;
  }

  void finish(const Taken& taken, uint32_t err, uint64_t end_ns) {
    if (TraceRecord* t = trace_at(taken.pos)) {
      t->end_ns = end_ns;
      t->result = err;
    }
    if (err != kOk) {
      uint32_t ok = kOk;
      __atomic_compare_exchange_n(&shared_->error, &ok, err, false,
                                  __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&shared_->done[taken.req.slot % kNumSlots], 1,
                       __ATOMIC_RELEASE);
  }

  uint32_t check(const IoReq& req) {
    if (req.file_idx >= fds_.size()) return kBadFile;
    std::lock_guard<std::mutex> lock(regions_mu_);
    for (const auto& r : regions_) {
      if (req.host_addr >= r.base &&
          req.host_addr + req.len <= r.base + r.bytes) {
        return kOk;
      }
    }
    return kBadAddress;
  }

  static void enter_poll_thread() {
    // Keep the idle sleep near 20 us instead of the default 50 us slack.
    prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
  }

  // io_mode 0: take stamped entries in order and queue them for the threads.
  void poll_loop() {
    enter_poll_thread();
    using Clock = std::chrono::steady_clock;
    uint64_t next = 0;
    auto last_entry = Clock::now();
    while (running_.load(std::memory_order_acquire)) {
      Taken taken;
      if (take(next, taken)) {
        {
          std::lock_guard<std::mutex> lock(mu_);
          queue_.push_back(taken);
        }
        cv_.notify_one();
        last_entry = Clock::now();
      } else if (Clock::now() - last_entry > poll_spin_) {
        std::this_thread::sleep_for(kPollSleep);
      } else {
        cpu_relax();
      }
    }
  }

  void work_loop() {
    while (true) {
      Taken taken;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] {
          return !queue_.empty() || !running_.load(std::memory_order_acquire);
        });
        if (queue_.empty()) return;
        taken = queue_.front();
        queue_.pop_front();
      }
      if (TraceRecord* t = trace_at(taken.pos)) t->start_ns = host_now_ns();
      const uint32_t err = serve(taken.req);
      finish(taken, err, host_now_ns());
    }
  }

  uint32_t serve(const IoReq& req) {
    const uint32_t err = check(req);
    if (err != kOk) return err;
    char* buf = reinterpret_cast<char*>(req.host_addr);
    const int fd = fds_[req.file_idx];
    uint32_t left = req.len;
    off_t off = static_cast<off_t>(req.file_off);
    while (left > 0) {
      const ssize_t got = req.op == kOpWrite ? pwrite(fd, buf, left, off)
                                             : pread(fd, buf, left, off);
      if (got < 0 && errno == EINTR) continue;
      // A read past the end of a sparse file's data returns zeros, but a read
      // past its size returns 0: both are errors here.
      if (got <= 0) return kIoFailed;
      buf += got;
      off += got;
      left -= static_cast<uint32_t>(got);
    }
    return kOk;
  }

  // io_mode 1 and 2: one thread takes entries, submits them with io_submit and
  // reaps completions, so no other thread has to wake up. While reads are in
  // flight and no entry is waiting, io_mode 1 sleeps in io_getevents (a
  // completion wakes it, like a blocking pread); io_mode 2 spins.
  void aio_loop() {
    enter_poll_thread();
    using Clock = std::chrono::steady_clock;
    struct Pending {
      Taken taken;
      iocb cb;
    };
    std::vector<Pending> table(kAioDepth);
    std::vector<uint32_t> free_list;
    for (uint32_t i = kAioDepth; i > 0; --i) free_list.push_back(i - 1);
    std::vector<iocb*> batch;
    std::vector<uint32_t> batch_index;
    std::vector<io_event> events(kAioDepth);
    uint32_t in_flight = 0;
    uint64_t next = 0;
    auto last_activity = Clock::now();

    auto reap = [&](long min_events, timespec* timeout) -> long {
      const long n =
          syscall(SYS_io_getevents, aio_, min_events,
                  static_cast<long>(kAioDepth), events.data(), timeout);
      const uint64_t now = host_now_ns();
      for (long k = 0; k < n; ++k) {
        const uint32_t i = static_cast<uint32_t>(events[k].data);
        Pending& p = table[i];
        const bool ok = events[k].res == static_cast<int64_t>(p.taken.req.len);
        finish(p.taken, ok ? kOk : kIoFailed, now);
        free_list.push_back(i);
        --in_flight;
      }
      return n > 0 ? n : 0;
    };

    while (running_.load(std::memory_order_acquire) || in_flight > 0) {
      bool progressed = false;
      while (running_.load(std::memory_order_relaxed) && !free_list.empty() &&
             batch.size() < kAioBatch) {
        Taken taken;
        if (!take(next, taken)) break;
        progressed = true;
        const uint32_t err = check(taken.req);
        if (err != kOk) {
          finish(taken, err, host_now_ns());
          continue;
        }
        const uint32_t i = free_list.back();
        free_list.pop_back();
        Pending& p = table[i];
        p.taken = taken;
        std::memset(&p.cb, 0, sizeof(p.cb));
        p.cb.aio_data = i;
        p.cb.aio_lio_opcode =
            taken.req.op == kOpWrite ? IOCB_CMD_PWRITE : IOCB_CMD_PREAD;
        p.cb.aio_fildes = static_cast<uint32_t>(fds_[taken.req.file_idx]);
        p.cb.aio_buf = taken.req.host_addr;
        p.cb.aio_nbytes = taken.req.len;
        p.cb.aio_offset = static_cast<int64_t>(taken.req.file_off);
        batch.push_back(&p.cb);
        batch_index.push_back(i);
      }
      size_t submitted = 0;
      int retries = 0;
      while (submitted < batch.size()) {
        const uint64_t now = host_now_ns();
        for (size_t k = submitted; k < batch.size(); ++k) {
          if (TraceRecord* t = trace_at(table[batch_index[k]].taken.pos)) {
            t->start_ns = now;
          }
        }
        const long r = syscall(SYS_io_submit, aio_,
                               static_cast<long>(batch.size() - submitted),
                               batch.data() + submitted);
        if (r > 0) {
          submitted += static_cast<size_t>(r);
          in_flight += static_cast<uint32_t>(r);
          continue;
        }
        if (r < 0 && (errno == EAGAIN || errno == EINTR) && ++retries < 1000) {
          timespec short_wait{0, 100000};
          reap(in_flight > 0 ? 1 : 0, &short_wait);
          continue;
        }
        // The first remaining request was refused: fail it and go on.
        const uint32_t i = batch_index[submitted];
        finish(table[i].taken, kIoFailed, host_now_ns());
        free_list.push_back(i);
        ++submitted;
      }
      batch.clear();
      batch_index.clear();
      timespec no_wait{0, 0};
      if (in_flight > 0 && reap(0, &no_wait) > 0) progressed = true;
      if (progressed) {
        last_activity = Clock::now();
      } else if (in_flight > 0) {
        if (io_mode_ == kIoAioSpin) {
          cpu_relax();
        } else {
          timespec block{0, kAioBlockNs};
          if (reap(1, &block) > 0) last_activity = Clock::now();
        }
      } else if (Clock::now() - last_activity > poll_spin_) {
        std::this_thread::sleep_for(kPollSleep);
      } else {
        cpu_relax();
      }
    }
  }

  bool cuda_mapped_;
  int io_mode_;
  std::chrono::microseconds poll_spin_;
  std::vector<TraceRecord> trace_;
  std::string error_text_;
  std::vector<int> fds_;
  aio_context_t aio_ = 0;
  std::mutex regions_mu_;
  std::vector<Region> regions_;
  RingShared* shared_ = nullptr;
  RingShared* shared_dev_ = nullptr;

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Taken> queue_;

  std::atomic<bool> running_{true};
  std::thread poller_;
  std::vector<std::thread> workers_;

  std::atomic<uint64_t> host_reserve_{0};
  std::atomic<uint64_t> host_expected_[kNumSlots] = {};
};

}  // namespace hisparse_ssd

extern "C" {

// Returns an engine handle, or nullptr with the reason in `error` (up to
// error_len bytes, NUL terminated). io_mode: 0 threads, 1 AIO, 2 AIO that
// spins while reads are in flight.
void* hsd_create(const char* const* paths, int num_paths, int writable,
                 int num_threads, int cuda_mapped, int io_mode,
                 int64_t poll_spin_us, int64_t trace_entries, char* error,
                 int error_len) {
  std::vector<std::string> path_list(paths, paths + num_paths);
  auto* engine = new hisparse_ssd::Engine(path_list, writable != 0, num_threads,
                                          cuda_mapped != 0, io_mode,
                                          poll_spin_us, trace_entries);
  if (!engine->error_text().empty()) {
    if (error != nullptr && error_len > 0) {
      std::strncpy(error, engine->error_text().c_str(), error_len - 1);
      error[error_len - 1] = '\0';
    }
    delete engine;
    return nullptr;
  }
  return engine;
}

void hsd_destroy(void* engine) {
  delete static_cast<hisparse_ssd::Engine*>(engine);
}

void hsd_add_region(void* engine, uint64_t base, uint64_t bytes) {
  static_cast<hisparse_ssd::Engine*>(engine)->add_region(base, bytes);
}

uint64_t hsd_ring_device_ptr(void* engine) {
  return reinterpret_cast<uint64_t>(
      static_cast<hisparse_ssd::Engine*>(engine)->shared_dev());
}

uint32_t hsd_error(void* engine) {
  return static_cast<hisparse_ssd::Engine*>(engine)->shared()->error;
}

uint64_t hsd_done(void* engine, int slot) {
  return static_cast<hisparse_ssd::Engine*>(engine)
      ->shared()
      ->done[slot % hisparse_ssd::kNumSlots];
}

uint32_t hsd_submit_host(void* engine, const int64_t* words, uint32_t n,
                         int slot) {
  return static_cast<hisparse_ssd::Engine*>(engine)->submit_host(
      words, n, static_cast<uint16_t>(slot % hisparse_ssd::kNumSlots));
}

uint32_t hsd_wait_host(void* engine, int slot, int64_t timeout_ms) {
  return static_cast<hisparse_ssd::Engine*>(engine)->wait_host(
      static_cast<uint16_t>(slot % hisparse_ssd::kNumSlots), timeout_ms);
}

int64_t hsd_trace(void* engine, int64_t* out, int64_t max_records) {
  return static_cast<hisparse_ssd::Engine*>(engine)->copy_trace(out,
                                                                max_records);
}

// GPU globaltimer when the last wait on `slot` started (which = 0), saw the
// slot complete (which = 1), or when the last submit to it started (which = 2).
uint64_t hsd_wait_time(void* engine, int slot, int which) {
  auto* shared = static_cast<hisparse_ssd::Engine*>(engine)->shared();
  const int s = slot % hisparse_ssd::kNumSlots;
  if (which == 2) return shared->submit_begin_ns[s];
  return which == 0 ? shared->wait_begin_ns[s] : shared->wait_end_ns[s];
}

int hsd_clock_watch(void* engine, int64_t timeout_ms, uint64_t* gpu_ns,
                    uint64_t* host_ns) {
  return static_cast<hisparse_ssd::Engine*>(engine)->clock_watch(
      timeout_ms, gpu_ns, host_ns);
}

uint64_t hsd_now_ns() { return hisparse_ssd::host_now_ns(); }
int hsd_num_slots() { return hisparse_ssd::kNumSlots; }
int hsd_ring_capacity() { return hisparse_ssd::kRingCapacity; }

}  // extern "C"

#ifndef HISPARSE_SSD_NO_TORCH

namespace {

void check_slot(int64_t slot, torch::stable::Tensor const& expected) {
  STD_TORCH_CHECK(
      slot >= 0 && slot < hisparse_ssd::kNumSlots && slot < expected.numel(),
      "SSD completion slot out of range: ", slot);
}

void check_counters(torch::stable::Tensor const& reserve,
                    torch::stable::Tensor const& expected) {
  STD_TORCH_CHECK(
      reserve.is_cuda() && expected.is_cuda() &&
          reserve.scalar_type() == torch::headeronly::ScalarType::Long &&
          expected.scalar_type() == torch::headeronly::ScalarType::Long &&
          reserve.numel() >= 1 && expected.is_contiguous(),
      "SSD reserve/expected must be contiguous int64 CUDA tensors");
}

void check_launch(const char* what) {
  const cudaError_t launch_error = cudaGetLastError();
  STD_TORCH_CHECK(launch_error == cudaSuccess, "HiSparse SSD ", what,
                  " launch failed: ", cudaGetErrorString(launch_error));
}

// Device address of a pinned CPU tensor, or nullptr if it is not pinned (as
// in hisparse_kernels.cu).
const char* pinned_device_pointer(const torch::stable::Tensor& tensor) {
  if (!tensor.device().is_cpu()) return nullptr;
  cudaPointerAttributes attributes{};
  if (cudaPointerGetAttributes(&attributes, tensor.const_data_ptr()) !=
      cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  if (attributes.type != cudaMemoryTypeHost) return nullptr;
  #ifdef USE_ROCM
  return static_cast<const char*>(attributes.devicePointer);
  #else
  return static_cast<const char*>(tensor.const_data_ptr());
  #endif
}

}  // namespace

// Submit reqs[:count] (int64 [N, 3], count int32 [1] read on the device) to
// the ring at ring_ptr and count them against `slot`.
void hisparse_ssd_submit(torch::stable::Tensor const& reqs,
                         torch::stable::Tensor const& count,
                         torch::stable::Tensor& reserve,
                         torch::stable::Tensor& expected, int64_t ring_ptr,
                         int64_t slot) {
  STD_TORCH_CHECK(reqs.is_cuda() && count.is_cuda(),
                  "SSD requests must be on CUDA");
  STD_TORCH_CHECK(reqs.scalar_type() == torch::headeronly::ScalarType::Long &&
                      reqs.dim() == 2 && reqs.size(1) == 3 &&
                      reqs.is_contiguous(),
                  "SSD requests must be a contiguous int64 [N, 3] tensor");
  STD_TORCH_CHECK(count.scalar_type() == torch::headeronly::ScalarType::Int &&
                      count.numel() >= 1,
                  "SSD request count must be int32");
  check_counters(reserve, expected);
  check_slot(slot, expected);
  STD_TORCH_CHECK(ring_ptr != 0, "SSD ring is not mapped on the device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      reqs.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  hisparse_ssd::hisparse_ssd_submit_kernel<<<1, 256, 0, stream>>>(
      reqs.const_data_ptr<int64_t>(), count.const_data_ptr<int32_t>(),
      reqs.size(0),
      static_cast<unsigned long long*>(reserve.mutable_data_ptr()),
      static_cast<unsigned long long*>(expected.mutable_data_ptr()),
      reinterpret_cast<hisparse_ssd::RingShared*>(ring_ptr),
      static_cast<uint16_t>(slot));
  check_launch("submit");
}

// Make the current stream wait until `slot` served what was submitted to it.
void hisparse_ssd_wait(torch::stable::Tensor const& expected, int64_t ring_ptr,
                       int64_t slot) {
  STD_TORCH_CHECK(expected.is_cuda() && expected.scalar_type() ==
                                            torch::headeronly::ScalarType::Long,
                  "SSD expected counts must be int64 CUDA");
  check_slot(slot, expected);
  STD_TORCH_CHECK(ring_ptr != 0, "SSD ring is not mapped on the device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      expected.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  hisparse_ssd::hisparse_ssd_wait_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const unsigned long long*>(
          expected.const_data_ptr<int64_t>()),
      reinterpret_cast<hisparse_ssd::RingShared*>(ring_ptr),
      static_cast<uint16_t>(slot));
  check_launch("wait");
}

// Write the GPU clock to the ring for hsd_clock_watch (the tensor only names
// the device).
void hisparse_ssd_clock(torch::stable::Tensor const& device_tensor,
                        int64_t ring_ptr) {
  STD_TORCH_CHECK(device_tensor.is_cuda(), "SSD clock needs a CUDA tensor");
  STD_TORCH_CHECK(ring_ptr != 0, "SSD ring is not mapped on the device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      device_tensor.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  hisparse_ssd::hisparse_ssd_clock_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<hisparse_ssd::RingShared*>(ring_ptr));
  check_launch("clock");
}

// Verify mode (see hisparse_ssd_verify_kernel). host_cache: pinned CPU
// [rows, width]; hot_cache: CUDA [blocks, block_size, width]; host_rows,
// dst_rows: int32 [R, top_k] compact entries, counts: int32 [R]; stats: int64.
void hisparse_ssd_verify(torch::stable::Tensor const& host_cache,
                         torch::stable::Tensor const& hot_cache,
                         torch::stable::Tensor const& host_rows,
                         torch::stable::Tensor const& dst_rows,
                         torch::stable::Tensor const& counts,
                         torch::stable::Tensor& stats, int64_t checked_index,
                         int64_t mismatch_index) {
  const char* host_ptr = pinned_device_pointer(host_cache);
  STD_TORCH_CHECK(host_ptr != nullptr, "host_cache must be pinned CPU memory");
  STD_TORCH_CHECK(hot_cache.is_cuda() && hot_cache.dim() == 3,
                  "hot_cache must be CUDA [num_blocks, block_size, width]");
  const auto hot_element = static_cast<int64_t>(hot_cache.element_size());
  const int64_t row_bytes = hot_cache.size(-1) * hot_element;
  const int64_t hot_block_stride = hot_cache.stride(0) * hot_element;
  STD_TORCH_CHECK(row_bytes % 16 == 0 &&
                      hot_cache.stride(1) * hot_element == row_bytes &&
                      hot_block_stride % 16 == 0,
                  "hot-cache rows must be contiguous 16-byte multiples");
  STD_TORCH_CHECK(host_cache.dim() == 2 && host_cache.is_contiguous() &&
                      host_cache.size(1) *
                              static_cast<int64_t>(host_cache.element_size()) ==
                          row_bytes,
                  "host_cache must be contiguous [rows, width] like hot_cache");
  STD_TORCH_CHECK(
      host_rows.is_cuda() && dst_rows.is_cuda() && counts.is_cuda() &&
          host_rows.scalar_type() == torch::headeronly::ScalarType::Int &&
          dst_rows.scalar_type() == torch::headeronly::ScalarType::Int &&
          counts.scalar_type() == torch::headeronly::ScalarType::Int &&
          host_rows.dim() == 2 && dst_rows.dim() == 2 &&
          host_rows.size(0) == dst_rows.size(0) &&
          host_rows.size(1) == dst_rows.size(1) &&
          counts.numel() >= host_rows.size(0) && host_rows.is_contiguous() &&
          dst_rows.is_contiguous() && counts.is_contiguous(),
      "verify plan must be matching contiguous int32 CUDA tensors");
  STD_TORCH_CHECK(
      stats.is_cuda() &&
          stats.scalar_type() == torch::headeronly::ScalarType::Long &&
          stats.is_contiguous() && checked_index >= 0 &&
          checked_index < stats.numel() && mismatch_index >= 0 &&
          mismatch_index < stats.numel(),
      "verify stats must be int64 CUDA with both indices");
  const auto num_rows = static_cast<int32_t>(host_rows.size(0));
  const auto top_k = static_cast<int32_t>(host_rows.size(1));
  if (num_rows == 0 || top_k == 0) return;
  constexpr int kTargetBlocks = 64;
  const dim3 grid(std::min(num_rows, kTargetBlocks),
                  std::min(8, std::max(1, kTargetBlocks / num_rows)));
  const auto hot_block_size = static_cast<int32_t>(hot_cache.size(1));
  const torch::stable::accelerator::DeviceGuard device_guard(
      hot_cache.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
  hisparse_ssd::hisparse_ssd_verify_kernel<<<grid, 256, 0, stream>>>(
      host_ptr, static_cast<const char*>(hot_cache.const_data_ptr()),
      host_rows.const_data_ptr<int32_t>(), dst_rows.const_data_ptr<int32_t>(),
      counts.const_data_ptr<int32_t>(),
      static_cast<unsigned long long*>(stats.mutable_data_ptr()), checked_index,
      mismatch_index, host_cache.size(0), hot_cache.size(0) * hot_block_size,
      row_bytes, hot_block_stride, hot_block_size, top_k, num_rows);
  check_launch("verify");
}

  #ifndef HISPARSE_SSD_NS
    #define HISPARSE_SSD_NS _hisparse_ssd
  #endif
  // One more macro level, so that HISPARSE_SSD_NS expands before
  // STABLE_TORCH_LIBRARY pastes it.
  #define HISPARSE_SSD_LIBRARY(NS, M) STABLE_TORCH_LIBRARY(NS, M)
  #define HISPARSE_SSD_LIBRARY_IMPL(NS, K, M) \
    STABLE_TORCH_LIBRARY_IMPL(NS, K, M)

HISPARSE_SSD_LIBRARY(HISPARSE_SSD_NS, ops) {
  ops.def(
      "hisparse_ssd_submit(Tensor reqs, Tensor count, Tensor! reserve,"
      "                    Tensor! expected, int ring_ptr, int slot) -> ()");
  ops.def("hisparse_ssd_wait(Tensor expected, int ring_ptr, int slot) -> ()");
  ops.def("hisparse_ssd_clock(Tensor device_tensor, int ring_ptr) -> ()");
  ops.def(
      "hisparse_ssd_verify(Tensor host_cache, Tensor hot_cache,"
      "                    Tensor host_rows, Tensor dst_rows, Tensor counts,"
      "                    Tensor! stats, int checked_index,"
      "                    int mismatch_index) -> ()");
}

HISPARSE_SSD_LIBRARY_IMPL(HISPARSE_SSD_NS, CUDA, ops) {
  ops.impl("hisparse_ssd_submit", TORCH_BOX(&hisparse_ssd_submit));
  ops.impl("hisparse_ssd_wait", TORCH_BOX(&hisparse_ssd_wait));
  ops.impl("hisparse_ssd_clock", TORCH_BOX(&hisparse_ssd_clock));
  ops.impl("hisparse_ssd_verify", TORCH_BOX(&hisparse_ssd_verify));
}

#endif  // HISPARSE_SSD_NO_TORCH
