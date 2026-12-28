// Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>
#include <limits>
#include <string>

namespace phi {

// Host-side checks for the deterministic RoIAlign backward kernel. The kernel
// materializes, per contribution, five int64 arrays (keys, sorted keys,
// positions, sorted positions, source bins) and one weight array of the input
// dtype, so the per-contribution footprint is 40 + sizeof(T) bytes.
struct RoiAlignDeterministicLimits {
  // Contributions are indexed with int32 by the CUDA sort.
  static constexpr int64_t kMaxItems =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  // keys, sorted keys, positions, sorted positions and source bins, plus
  // one weight of the input dtype, per contribution.
  static constexpr int64_t kNumIndexArrays = 5;
  static constexpr int64_t kBytesPerItemIndex =
      kNumIndexArrays * sizeof(int64_t);
  // RoI counts/offsets, sized by the RoI number rather than the contributions.
  static constexpr int64_t kBytesPerRoi = 2 * sizeof(int64_t);
};

// Temporary bytes of the per-contribution arrays, excluding the CUB scan and
// sort workspaces, which the kernel queries from CUB itself.
inline int64_t RoiAlignDeterministicItemBytes(int64_t items, int64_t item_size) {
  const int64_t per_item =
      RoiAlignDeterministicLimits::kBytesPerItemIndex + item_size;
  return items > 0 && items <= (std::numeric_limits<int64_t>::max() / per_item)
             ? items * per_item
             : std::numeric_limits<int64_t>::max();
}

// Returns an empty string when the request is safe, otherwise the reason.
// `total_device_bytes` is the physical device memory; the check is a necessary
// condition only, it cannot guarantee that the remaining free memory suffices.
inline std::string CheckRoiAlignDeterministicItems(
    int64_t items,
    int64_t item_size,
    int64_t rois,
    int64_t total_device_bytes,
    int64_t cub_scan_bytes,
    int64_t cub_sort_bytes,
    int64_t pixels) {
  if (items <= 0) return "";
  if (items > RoiAlignDeterministicLimits::kMaxItems) {
    return "deterministic roi_align backward needs " + std::to_string(items) +
           " contributions, exceeding the int32 index range of " +
           std::to_string(RoiAlignDeterministicLimits::kMaxItems);
  }
  const int64_t max_bytes = std::numeric_limits<int64_t>::max();
  const int64_t bytes_per_roi = RoiAlignDeterministicLimits::kBytesPerRoi;
  const int64_t per_item =
      RoiAlignDeterministicLimits::kBytesPerItemIndex + item_size;
  // Reject negative or oversized counts before any arithmetic.
  if (rois < 0 || rois > RoiAlignDeterministicLimits::kMaxItems) {
    return "deterministic roi_align backward got an invalid RoI count";
  }
  if (pixels < 0 || pixels > max_bytes / bytes_per_roi) {
    return "deterministic roi_align backward got an invalid pixel count";
  }
  if (rois > (max_bytes - pixels * bytes_per_roi) / bytes_per_roi) {
    return "deterministic roi_align backward temporary size overflows int64";
  }
  if (cub_scan_bytes < 0 || cub_sort_bytes < 0 ||
      cub_scan_bytes > max_bytes - cub_sort_bytes) {
    return "deterministic roi_align backward temporary size overflows int64";
  }
  const int64_t pixel_bytes = pixels * bytes_per_roi;
  const int64_t cub_bytes = cub_scan_bytes + cub_sort_bytes;
  if (rois * bytes_per_roi > max_bytes - pixel_bytes ||
      cub_bytes > max_bytes - pixel_bytes - rois * bytes_per_roi) {
    return "deterministic roi_align backward temporary size overflows int64";
  }
  const int64_t fixed_bytes = rois * bytes_per_roi + pixel_bytes + cub_bytes;
  if (items > (max_bytes - fixed_bytes) / per_item) {
    return "deterministic roi_align backward temporary size overflows int64";
  }
  const int64_t needed = items * per_item + fixed_bytes;
  if (total_device_bytes > 0 && needed > total_device_bytes) {
    return "deterministic roi_align backward needs " + std::to_string(needed) +
           " bytes of temporary memory, more than the device total capacity of " +
           std::to_string(total_device_bytes) +
           " bytes; reduce the batch size or the RoI count";
  }
  return "";
}

}  // namespace phi