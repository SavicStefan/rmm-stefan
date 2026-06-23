/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/binning_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr int min_bin_exponent{9};  // 512 B
constexpr std::size_t request_count{1024};

enum class insert_order { sorted, shuffled };

enum class request_pattern { first, last, miss, random };

class noop_resource {
 public:
  void* allocate([[maybe_unused]] cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment)
  {
    benchmark::DoNotOptimize(bytes);
    benchmark::DoNotOptimize(alignment);
    auto* ptr = static_cast<void*>(buffer_);
    benchmark::DoNotOptimize(ptr);
    return ptr;
  }

  void deallocate([[maybe_unused]] cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    benchmark::DoNotOptimize(ptr);
    benchmark::DoNotOptimize(bytes);
    benchmark::DoNotOptimize(alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    return allocate(rmm::cuda_stream_view{}, bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    deallocate(rmm::cuda_stream_view{}, ptr, bytes, alignment);
  }

  bool operator==(noop_resource const&) const noexcept { return true; }
  bool operator!=(noop_resource const&) const noexcept { return false; }

  constexpr friend void get_property(noop_resource const&, cuda::mr::device_accessible) noexcept {}

 private:
  alignas(rmm::CUDA_ALLOCATION_ALIGNMENT) inline static std::byte
    buffer_[rmm::CUDA_ALLOCATION_ALIGNMENT]{};
};

static_assert(cuda::mr::resource_with<noop_resource, cuda::mr::device_accessible>);

std::vector<std::size_t> make_bin_sizes(std::size_t num_bins)
{
  std::vector<std::size_t> sizes;
  sizes.reserve(num_bins);

  for (std::size_t i = 0; i < num_bins; ++i) {
    sizes.push_back(std::size_t{1} << (min_bin_exponent + static_cast<int>(i)));
  }

  return sizes;
}

void shuffle_bins(std::vector<std::size_t>& sizes)
{
  std::mt19937 generator{0};
  std::shuffle(sizes.begin(), sizes.end(), generator);
}

std::vector<std::size_t> make_insert_sizes(std::size_t num_bins, insert_order order)
{
  auto sizes = make_bin_sizes(num_bins);
  if (order == insert_order::shuffled) { shuffle_bins(sizes); }
  return sizes;
}

void add_bins(rmm::mr::binning_memory_resource& mr,
              std::vector<std::size_t> const& bin_sizes,
              noop_resource& bin_resource)
{
  for (auto const bin_size : bin_sizes) {
    mr.add_bin(bin_size, rmm::device_async_resource_ref{bin_resource});
  }
}

std::vector<std::size_t> make_request_sizes(std::vector<std::size_t> const& bin_sizes,
                                            request_pattern pattern)
{
  switch (pattern) {
    case request_pattern::first: return {bin_sizes.front()};
    case request_pattern::last: return {bin_sizes.back()};
    case request_pattern::miss: return {bin_sizes.back() + rmm::CUDA_ALLOCATION_ALIGNMENT};
    case request_pattern::random: {
      std::vector<std::size_t> requests;
      requests.reserve(request_count);

      std::mt19937 generator{0};
      std::uniform_int_distribution<std::size_t> distribution(
        1, bin_sizes.back() + rmm::CUDA_ALLOCATION_ALIGNMENT);
      for (std::size_t i = 0; i < request_count; ++i) {
        requests.push_back(distribution(generator));
      }
      return requests;
    }
  }

  return {};
}

void BM_BinningAddBins(benchmark::State& state, insert_order order)
{
  auto const num_bins = static_cast<std::size_t>(state.range(0));
  auto const bin_sizes = make_insert_sizes(num_bins, order);

  noop_resource upstream;
  noop_resource bin_resource;

  for (auto _ : state) {  // NOLINT(clang-analyzer-deadcode.DeadStores)
    rmm::mr::binning_memory_resource mr{upstream};
    add_bins(mr, bin_sizes, bin_resource);
    benchmark::DoNotOptimize(&mr);
    benchmark::ClobberMemory();
  }

  state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                          static_cast<std::int64_t>(num_bins));
}

void BM_BinningRoute(benchmark::State& state, insert_order order, request_pattern pattern)
{
  auto const num_bins     = static_cast<std::size_t>(state.range(0));
  auto const bin_sizes    = make_bin_sizes(num_bins);
  auto const insert_sizes = make_insert_sizes(num_bins, order);
  auto const requests     = make_request_sizes(bin_sizes, pattern);

  noop_resource upstream;
  noop_resource bin_resource;
  rmm::mr::binning_memory_resource mr{upstream};
  add_bins(mr, insert_sizes, bin_resource);

  auto const stream = rmm::cuda_stream_view{};
  std::size_t request_index{};

  for (auto _ : state) {  // NOLINT(clang-analyzer-deadcode.DeadStores)
    auto const bytes = requests[request_index++];
    if (request_index == requests.size()) { request_index = 0; }

    auto* ptr = mr.allocate(stream, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    benchmark::DoNotOptimize(ptr);
    mr.deallocate(stream, ptr, bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
  }

  state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()));
}

void apply_bin_counts(benchmark::Benchmark* bench)
{
  bench->Args({5})->Args({8})->Args({16})->Args({32})->Args({64})->Unit(benchmark::kNanosecond);
}

}  // namespace

BENCHMARK_CAPTURE(BM_BinningAddBins, sorted, insert_order::sorted)->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningAddBins, shuffled, insert_order::shuffled)->Apply(apply_bin_counts);

BENCHMARK_CAPTURE(BM_BinningRoute,
                  sorted_first,
                  insert_order::sorted,
                  request_pattern::first)
  ->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningRoute, sorted_last, insert_order::sorted, request_pattern::last)
  ->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningRoute, sorted_miss, insert_order::sorted, request_pattern::miss)
  ->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningRoute, sorted_random, insert_order::sorted, request_pattern::random)
  ->Apply(apply_bin_counts);

BENCHMARK_CAPTURE(BM_BinningRoute,
                  shuffled_first,
                  insert_order::shuffled,
                  request_pattern::first)
  ->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningRoute, shuffled_last, insert_order::shuffled, request_pattern::last)
  ->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningRoute, shuffled_miss, insert_order::shuffled, request_pattern::miss)
  ->Apply(apply_bin_counts);
BENCHMARK_CAPTURE(BM_BinningRoute, shuffled_random, insert_order::shuffled, request_pattern::random)
  ->Apply(apply_bin_counts);

BENCHMARK_MAIN();
