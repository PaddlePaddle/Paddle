cc_test(gin_gather_route_test SRCS gin_gather_route_test.cc)
paddle_test(gin_rail_validation_test SRCS gin_rail_validation_test.cc)

if(WITH_GPU)
  nv_test(
    gin_overlap_sum_test
    SRCS gin_overlap_sum_test.cu
    DEPS gin_overlap_kernels)
endif()
