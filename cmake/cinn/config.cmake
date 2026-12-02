# The home path of ISL
# Required!
set(ISL_HOME "")

if(WITH_XPU_CADA)
  set(USE_OPENMP "")
else()
  set(USE_OPENMP "intel")
endif()
