cinn_cc_test(test_cinn_runtime SRCS cinn_runtime_test.cc DEPS cinn_runtime)

if(WITH_CUSTOM_DEVICE AND NOT WIN32)
  cinn_cc_test(
    test_cinn_custom_device_plugin
    SRCS
    cinn_custom_device_plugin_test.cc
    DEPS
    cinnapi
    phi_core
    SERIAL)
endif()

add_subdirectory(cuda)
