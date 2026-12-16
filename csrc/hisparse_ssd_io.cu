// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// GPU-submitted O_DIRECT file reads into pinned host memory for the HiSparse
// SSD tier (vllm/v1/hisparse/ssd.py).
//
// A one-CTA kernel reserves positions in a ring in host-mapped memory, writes
// its requests there and stamps each entry with its position. A CPU poller
// takes the entries in position order and hands them to I/O threads that
// serve them with pread/pwrite. Each request names a completion slot; a second
// kernel waits until the slot's completed count reaches the count submitted to
// it. Both are fixed-argument launches that read the request count from
// device memory, so they can be captured in a CUDA graph.
//
// The design follows SGLang's HiSparse SSD tier (sgl-project/sglang#57639,
// ssd_io.cu), with three changes: positions are reserved with a device atomic
// and published per entry, so kernels on several streams can submit at once;
// completions are counted per slot, so a layer waits only for its own reads;
// and submit and wait are separate launches, so other copies run while the
// reads are in flight.
//
// The engine's lifecycle is a C ABI (hsd_*) for ctypes. With cuda_mapped = 0
// the ring is ordinary host memory and hsd_submit_host / hsd_wait_host drive
// it from the CPU, which lets tests run the I/O threads without a GPU.

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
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
constexpr uint8_t kOpWrite = 1;
// Far longer than a healthy drive takes for one request.
constexpr unsigned long long kStallNs = 5ull * 1000 * 1000 * 1000;
// The poller spins this long after the last entry before it starts sleeping,
// so it stays awake across the layers of one decode step.
constexpr auto kPollSpin = std::chrono::milliseconds(2);
constexpr auto kPollSleep = std::chrono::microseconds(20);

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
  // position + 1 once the entry is written; the poller checks it.
  volatile uint64_t seq;
};
static_assert(sizeof(RingEntry) == 32);

// Shared by the GPU (through a host-mapped device pointer) and the CPU.
struct alignas(64) RingShared {
  volatile uint64_t consumed;  // CPU -> GPU: entries taken off the ring
  uint64_t pad0[7];
  volatile uint32_t error;  // sticky ErrorCode
  uint32_t pad1[15];
  volatile uint64_t done[kNumSlots];  // CPU -> GPU: requests served per slot
  RingEntry ring[kRingCapacity];
};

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
  unsigned long long seen = shared->done[slot];
  unsigned long long since = global_timer_ns();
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
  // The completion count before this stream's later reads of the payload.
  __threadfence_system();
}

struct Region {
  uint64_t base;
  uint64_t bytes;
};

class Engine {
 public:
  Engine(const std::vector<std::string>& paths, bool writable, int num_threads,
         bool cuda_mapped)
      : cuda_mapped_(cuda_mapped) {
    for (const auto& path : paths) {
      const int fd =
          open(path.c_str(), (writable ? O_RDWR : O_RDONLY) | O_DIRECT);
      if (fd < 0) {
        error_text_ =
            "cannot open " + path + " with O_DIRECT: " + std::strerror(errno);
        close_files();
        return;
      }
      fds_.push_back(fd);
    }
    void* shared = nullptr;
    if (cuda_mapped_) {
      if (cudaHostAlloc(&shared, sizeof(RingShared),
                        cudaHostAllocMapped | cudaHostAllocPortable) !=
          cudaSuccess) {
        error_text_ = "cudaHostAlloc of the SSD ring failed";
        close_files();
        return;
      }
    } else {
      shared = std::aligned_alloc(64, sizeof(RingShared));
      if (shared == nullptr) {
        error_text_ = "allocating the SSD ring failed";
        close_files();
        return;
      }
    }
    shared_ = static_cast<RingShared*>(shared);
    std::memset(shared, 0, sizeof(RingShared));
    if (cuda_mapped_) {
      if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&shared_dev_),
                                   shared, 0) != cudaSuccess) {
        error_text_ = "cudaHostGetDevicePointer of the SSD ring failed";
        return;
      }
    }
    poller_ = std::thread([this] { poll_loop(); });
    for (int i = 0; i < num_threads; ++i) {
      workers_.emplace_back([this] { work_loop(); });
    }
  }

  ~Engine() {
    running_.store(false, std::memory_order_release);
    cv_.notify_all();
    if (poller_.joinable()) poller_.join();
    for (auto& worker : workers_) worker.join();
    close_files();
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
      std::this_thread::yield();
    }
    return kOk;
  }

 private:
  void close_files() {
    for (int fd : fds_) close(fd);
    fds_.clear();
  }

  // Takes stamped entries in position order and queues them for the threads.
  void poll_loop() {
    using Clock = std::chrono::steady_clock;
    uint64_t next = 0;
    auto last_entry = Clock::now();
    while (running_.load(std::memory_order_acquire)) {
      RingEntry* entry = &shared_->ring[next % kRingCapacity];
      if (__atomic_load_n(&entry->seq, __ATOMIC_ACQUIRE) == next + 1) {
        const IoReq req = entry->req;
        {
          std::lock_guard<std::mutex> lock(mu_);
          queue_.push_back(req);
        }
        cv_.notify_one();
        ++next;
        __atomic_store_n(&shared_->consumed, next, __ATOMIC_RELEASE);
        last_entry = Clock::now();
      } else if (Clock::now() - last_entry > kPollSpin) {
        std::this_thread::sleep_for(kPollSleep);
      } else {
        std::this_thread::yield();
      }
    }
  }

  void work_loop() {
    while (true) {
      IoReq req;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] {
          return !queue_.empty() || !running_.load(std::memory_order_acquire);
        });
        if (queue_.empty()) return;
        req = queue_.front();
        queue_.pop_front();
      }
      const uint32_t err = serve(req);
      if (err != kOk) {
        uint32_t ok = kOk;
        __atomic_compare_exchange_n(&shared_->error, &ok, err, false,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
      }
      __atomic_fetch_add(&shared_->done[req.slot % kNumSlots], 1,
                         __ATOMIC_RELEASE);
    }
  }

  uint32_t serve(const IoReq& req) {
    if (req.file_idx >= fds_.size()) return kBadFile;
    bool inside = false;
    {
      std::lock_guard<std::mutex> lock(regions_mu_);
      for (const auto& r : regions_) {
        inside |= req.host_addr >= r.base &&
                  req.host_addr + req.len <= r.base + r.bytes;
      }
    }
    if (!inside) return kBadAddress;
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

  bool cuda_mapped_;
  std::string error_text_;
  std::vector<int> fds_;
  std::mutex regions_mu_;
  std::vector<Region> regions_;
  RingShared* shared_ = nullptr;
  RingShared* shared_dev_ = nullptr;

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<IoReq> queue_;

  std::atomic<bool> running_{true};
  std::thread poller_;
  std::vector<std::thread> workers_;

  std::atomic<uint64_t> host_reserve_{0};
  std::atomic<uint64_t> host_expected_[kNumSlots] = {};
};

}  // namespace hisparse_ssd

extern "C" {

// Returns an engine handle, or nullptr with the reason in `error` (up to
// error_len bytes, NUL terminated).
void* hsd_create(const char* const* paths, int num_paths, int writable,
                 int num_threads, int cuda_mapped, char* error, int error_len) {
  std::vector<std::string> path_list(paths, paths + num_paths);
  auto* engine = new hisparse_ssd::Engine(path_list, writable != 0, num_threads,
                                          cuda_mapped != 0);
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
  const cudaError_t launch_error = cudaGetLastError();
  STD_TORCH_CHECK(
      launch_error == cudaSuccess,
      "HiSparse SSD submit launch failed: ", cudaGetErrorString(launch_error));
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
  const cudaError_t launch_error = cudaGetLastError();
  STD_TORCH_CHECK(
      launch_error == cudaSuccess,
      "HiSparse SSD wait launch failed: ", cudaGetErrorString(launch_error));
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
}

HISPARSE_SSD_LIBRARY_IMPL(HISPARSE_SSD_NS, CUDA, ops) {
  ops.impl("hisparse_ssd_submit", TORCH_BOX(&hisparse_ssd_submit));
  ops.impl("hisparse_ssd_wait", TORCH_BOX(&hisparse_ssd_wait));
}

#endif  // HISPARSE_SSD_NO_TORCH
