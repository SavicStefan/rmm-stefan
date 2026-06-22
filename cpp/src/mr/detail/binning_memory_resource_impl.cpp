/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <rmm/aligned.hpp>
#include <rmm/mr/detail/binning_memory_resource_impl.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

namespace RMM_NAMESPACE {
namespace mr {
namespace detail {

binning_memory_resource_impl::binning_memory_resource_impl(
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream)
  : upstream_mr_{std::move(upstream)}
{
}

binning_memory_resource_impl::binning_memory_resource_impl(
  cuda::mr::any_resource<cuda::mr::device_accessible> upstream,
  int8_t min_size_exponent,
  int8_t max_size_exponent)
  : upstream_mr_{std::move(upstream)}
{
  for (auto i = min_size_exponent; i <= max_size_exponent; i++) {
    add_bin(1 << i);
  }
}

device_async_resource_ref binning_memory_resource_impl::get_upstream_resource() const noexcept
{
  return device_async_resource_ref{
    const_cast<cuda::mr::any_resource<cuda::mr::device_accessible>&>(upstream_mr_)};
}

void binning_memory_resource_impl::add_bin(std::size_t allocation_size,
                                           std::optional<device_async_resource_ref> bin_resource)
{
  allocation_size = align_up(allocation_size, rmm::CUDA_ALLOCATION_ALIGNMENT);

  auto const iter = std::lower_bound(
    resource_bins_.begin(),
    resource_bins_.end(),
    allocation_size,
    [](auto const& bin, std::size_t size) { return bin.first < size; });

  if (iter != resource_bins_.end() && iter->first == allocation_size) { return; }

  if (bin_resource.has_value()) {
    resource_bins_.insert(iter, {allocation_size, bin_resource.value()});
  } else {
    owned_bin_resources_.push_back(
      std::make_unique<fixed_size_memory_resource>(upstream_mr_, allocation_size));
    resource_bins_.insert(iter, {allocation_size, *owned_bin_resources_.back()});
  }
}

device_async_resource_ref binning_memory_resource_impl::get_resource_ref(std::size_t bytes)
{
  auto const iter = std::lower_bound(
    resource_bins_.cbegin(),
    resource_bins_.cend(),
    bytes,
    [](auto const& bin, std::size_t size) { return bin.first < size; });
  return (iter != resource_bins_.cend()) ? iter->second : get_upstream_resource();
}

void* binning_memory_resource_impl::allocate(cuda::stream_ref stream,
                                             std::size_t bytes,
                                             std::size_t alignment)
{
  return get_resource_ref(bytes).allocate(stream, bytes, alignment);
}

void binning_memory_resource_impl::deallocate(cuda::stream_ref stream,
                                              void* ptr,
                                              std::size_t bytes,
                                              std::size_t alignment) noexcept
{
  get_resource_ref(bytes).deallocate(stream, ptr, bytes, alignment);
}

void* binning_memory_resource_impl::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  return get_resource_ref(bytes).allocate(cuda_stream_view{}, bytes, alignment);
}

void binning_memory_resource_impl::deallocate_sync(void* ptr,
                                                   std::size_t bytes,
                                                   std::size_t alignment) noexcept
{
  get_resource_ref(bytes).deallocate(cuda_stream_view{}, ptr, bytes, alignment);
}

}  // namespace detail
}  // namespace mr
}  // namespace RMM_NAMESPACE
