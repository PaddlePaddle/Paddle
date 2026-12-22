/* Copyright (c) 2016 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */
#pragma once

#include <nccl.h>

#include <mutex>  // NOLINT

#include "paddle/phi/backends/dynload/dynamic_loader.h"
#include "paddle/phi/common/port.h"

#ifdef __cplusplus
extern "C" {
#endif
ncclResult_t ncclCommInitRank2(ncclComm_t* newcomm,
                               int nranks,
                               ncclUniqueId commId,
                               int myrank,
                               int param);

#if NCCL_VERSION_CODE < 21400
typedef struct ncclConfig_v21400 ncclConfig_t;
#endif

typedef struct ncclMemOptConfig ncclMemOptConfig_t;

ncclResult_t ncclCommInitRankConfigMemOpt(ncclComm_t* comm,
                                          int nranks,
                                          ncclUniqueId commId,
                                          int myrank,
                                          ncclConfig_t* config,
                                          ncclMemOptConfig_t* memopt_config);

ncclMemOptConfig_t* ncclCommGenMemOptConfig(const char* commName,
                                            int ll_buffsize,
                                            int ll128_buffsize,
                                            int simple_buffsize,
                                            int buffsize_align,
                                            int nchannels,
                                            const char* algoStr,
                                            const char* protoStr);

ncclResult_t ncclCommFreeMemOptConfig(ncclMemOptConfig_t* config);

// Host entry points of the NCCL device (LSA/GIN) API. They are declared in
// nccl_device.h (nccl_device/core.h in 2.30.x and 2.31.x), which must not be
// included here. The prototypes must match nccl_device.h exactly, so that both
// declarations can coexist when nccl_device.h is included after this header.
#if NCCL_VERSION_CODE >= 23007

// ncclDevComm is declared in core.h (in both 2.31 and 2.32); skip it if
// core.h has already been included.
#if !defined(_NCCL_DEVICE_CORE_H_)
struct ncclDevComm;
typedef struct ncclDevComm ncclDevComm_t;
#endif

// ncclDevCommRequirements, ncclCommProperties and the host functions are
// declared in host.h in 2.32+ and in core.h in 2.30/2.31.
#if NCCL_VERSION_CODE >= 23200
#if !defined(_NCCL_DEVICE_HOST_H_)
struct ncclDevCommRequirements;
typedef struct ncclDevCommRequirements ncclDevCommRequirements_t;
struct ncclCommProperties;
typedef struct ncclCommProperties ncclCommProperties_t;

ncclResult_t ncclCommQueryProperties(ncclComm_t comm,
                                     ncclCommProperties_t* props);
ncclResult_t ncclDevCommCreate(ncclComm_t comm,
                               ncclDevCommRequirements_t const* reqs,
                               ncclDevComm_t* outDevComm);
ncclResult_t ncclDevCommDestroy(ncclComm_t comm, ncclDevComm_t const* devComm);
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t window,
                                     size_t offset,
                                     int lsaRank,
                                     void** outPtr);
ncclResult_t ncclGetLsaMultimemDevicePointer(ncclWindow_t window,
                                             size_t offset,
                                             void** outPtr);
#endif
#else
#if !defined(_NCCL_DEVICE_CORE_H_)
struct ncclDevCommRequirements;
typedef struct ncclDevCommRequirements ncclDevCommRequirements_t;
struct ncclCommProperties;
typedef struct ncclCommProperties ncclCommProperties_t;

ncclResult_t ncclCommQueryProperties(ncclComm_t comm,
                                     ncclCommProperties_t* props);
ncclResult_t ncclDevCommCreate(ncclComm_t comm,
                               ncclDevCommRequirements_t const* reqs,
                               ncclDevComm_t* outDevComm);
ncclResult_t ncclDevCommDestroy(ncclComm_t comm, ncclDevComm_t const* devComm);
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t window,
                                     size_t offset,
                                     int lsaRank,
                                     void** outPtr);
ncclResult_t ncclGetLsaMultimemDevicePointer(ncclWindow_t window,
                                             size_t offset,
                                             void** outPtr);
#endif
#endif

#endif
#ifdef __cplusplus
}
#endif

namespace phi {
namespace dynload {

extern std::once_flag nccl_dso_flag;
extern void* nccl_dso_handle;

#define DECLARE_DYNAMIC_LOAD_NCCL_WRAP(__name)                   \
  struct DynLoad__##__name {                                     \
    static auto GetNCCLFunc() {                                  \
      using nccl_func = decltype(&::__name);                     \
      std::call_once(nccl_dso_flag, []() {                       \
        nccl_dso_handle = phi::dynload::GetNCCLDsoHandle();      \
      });                                                        \
      static void* p_##__name = dlsym(nccl_dso_handle, #__name); \
      return reinterpret_cast<nccl_func>(p_##__name);            \
    }                                                            \
                                                                 \
    template <typename... Args>                                  \
    auto operator()(Args... args) -> decltype(__name(args...)) { \
      return GetNCCLFunc()(args...);                             \
    }                                                            \
                                                                 \
    static bool IsValid() { return GetNCCLFunc() != nullptr; }   \
  };                                                             \
  extern DynLoad__##__name __name

#define NCCL_RAND_ROUTINE_EACH(__macro)  \
  __macro(ncclCommInitAll);              \
  __macro(ncclGetUniqueId);              \
  __macro(ncclCommInitRank);             \
  __macro(ncclCommInitRank2);            \
  __macro(ncclCommInitRankConfigMemOpt); \
  __macro(ncclCommGenMemOptConfig);      \
  __macro(ncclCommFreeMemOptConfig);     \
  __macro(ncclCommAbort);                \
  __macro(ncclCommDestroy);              \
  __macro(ncclCommCount);                \
  __macro(ncclCommCuDevice);             \
  __macro(ncclCommUserRank);             \
  __macro(ncclAllReduce);                \
  __macro(ncclBcast);                    \
  __macro(ncclAllGather);                \
  __macro(ncclGroupStart);               \
  __macro(ncclGroupEnd);                 \
  __macro(ncclReduce);                   \
  __macro(ncclReduceScatter);            \
  __macro(ncclCommGetAsyncError);        \
  __macro(ncclGetErrorString);

NCCL_RAND_ROUTINE_EACH(DECLARE_DYNAMIC_LOAD_NCCL_WRAP)

#if NCCL_VERSION_CODE >= 2212
#define NCCL_RAND_ROUTINE_EACH_AFTER_2212(__macro) __macro(ncclBroadcast);
NCCL_RAND_ROUTINE_EACH_AFTER_2212(DECLARE_DYNAMIC_LOAD_NCCL_WRAP)
#endif

#if NCCL_VERSION_CODE >= 2304
#define NCCL_RAND_ROUTINE_EACH_AFTER_2304(__macro) __macro(ncclGetVersion);
NCCL_RAND_ROUTINE_EACH_AFTER_2304(DECLARE_DYNAMIC_LOAD_NCCL_WRAP)
#endif

#if NCCL_VERSION_CODE >= 2703
#define NCCL_RAND_ROUTINE_EACH_AFTER_2703(__macro) \
  __macro(ncclSend);                               \
  __macro(ncclRecv);
NCCL_RAND_ROUTINE_EACH_AFTER_2703(DECLARE_DYNAMIC_LOAD_NCCL_WRAP)
#endif

#if NCCL_VERSION_CODE >= 21100
#define NCCL_RAND_ROUTINE_EACH_AFTER_21100(__macro) \
  __macro(ncclRedOpCreatePreMulSum);                \
  __macro(ncclRedOpDestroy);
NCCL_RAND_ROUTINE_EACH_AFTER_21100(DECLARE_DYNAMIC_LOAD_NCCL_WRAP)
#endif

// Entry points the zero-SM (NCCL_CTA_POLICY_ZERO) communication paths need.
// The individual symbols appeared earlier (ncclCommInitRankConfig in 2.14,
// ncclMemAlloc in 2.19, ncclCommWindowRegister in 2.27, ncclAlltoAll in 2.29),
// but the hierarchical zero-SM collectives only work from 2.30.7 on, so they
// are gated as one group on that version: below it the feature is refused
// rather than silently degraded.
// ncclDevCommCreate / ncclDevCommDestroy / ncclGetLsaDevicePointer are the host
// entry points of the device (LSA/GIN) API used by the GIN primitives of
// ProcessGroupNCCL; they are present from 2.30.7 on as well.
#if NCCL_VERSION_CODE >= 23007
#define NCCL_RAND_ROUTINE_EACH_AFTER_23007(__macro) \
  __macro(ncclCommInitRankConfig);                  \
  __macro(ncclMemAlloc);                            \
  __macro(ncclMemFree);                             \
  __macro(ncclCommRegister);                        \
  __macro(ncclCommDeregister);                      \
  __macro(ncclCommWindowRegister);                  \
  __macro(ncclCommWindowDeregister);                \
  __macro(ncclAlltoAll);                            \
  __macro(ncclCommQueryProperties);                 \
  __macro(ncclDevCommCreate);                       \
  __macro(ncclDevCommDestroy);                      \
  __macro(ncclGetLsaDevicePointer);                 \
  __macro(ncclGetLsaMultimemDevicePointer);
NCCL_RAND_ROUTINE_EACH_AFTER_23007(DECLARE_DYNAMIC_LOAD_NCCL_WRAP)
#endif

}  // namespace dynload
}  // namespace phi
