cc_test(gin_gather_route_test SRCS gin_gather_route_test.cc)
paddle_test(gin_intra_copy_2d_test SRCS gin_intra_copy_2d_test.cc)

if(WITH_GPU)
  nv_test(
    gin_overlap_sum_test
    SRCS gin_overlap_sum_test.cu
    DEPS gin_overlap_kernels)
endif()
