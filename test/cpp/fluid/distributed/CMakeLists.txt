cc_test(gin_gather_route_test SRCS gin_gather_route_test.cc)
cc_test(gin_comm_batch_test SRCS gin_comm_batch_test.cc)

if(WITH_GPU)
  nv_test(
    gin_overlap_sum_test
    SRCS gin_overlap_sum_test.cu
    DEPS gin_overlap_kernels)
endif()
