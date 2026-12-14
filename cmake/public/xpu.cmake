# ---[ xpu

# Poor man's include guard
if(TARGET torch::xpurt)
  return()
endif()

# "icx" is a closed source DPC++ compiler shipped with oneAPI Toolkits
# "dpclang" is an open source DPC++ compiler shipped with Linux distros

# XPU_SYCL_COMPILER selects the SYCL toolchain if the SYCL language is not
# enabled. Otherwise FindSYCLToolkit uses CMAKE_SYCL_COMPILER_ID.
if(NOT CMAKE_SYCL_COMPILER_ID)
  # Check if the XPU_SYCL_COMPILER is NOT already set (e.g. from -D command line)
  if(NOT DEFINED XPU_SYCL_COMPILER)
      if(DEFINED ENV{XPU_SYCL_COMPILER})
          set(XPU_SYCL_COMPILER "$ENV{XPU_SYCL_COMPILER}")
      else()
          set(XPU_SYCL_COMPILER "icx")
      endif()
  endif()

  # Finalize the setting as a CACHE variable so it appears in cache files
  set(XPU_SYCL_COMPILER "${XPU_SYCL_COMPILER}" CACHE STRING "SYCL compiler to use")
endif()

set(XPU_HOST_CXX_DEFINITIONS)

# Find SYCL library.
find_package(SYCLToolkit REQUIRED)
if(NOT SYCL_FOUND)
  if(_USE_XPU_EXPLICITLY_SET AND USE_XPU)
    message(FATAL_ERROR
      "PyTorch: XPU was explicitly requested (USE_XPU=1) but cannot be found. "
      "Please check your oneAPI/SYCL installation and ensure SYCL_ROOT or "
      "CMPLR_ROOT is set correctly. "
      "If you want to build without XPU, please set USE_XPU=0.")
  endif()
  set(PYTORCH_FOUND_XPU FALSE)
  # Exit early to avoid populating XPU_HOST_CXX_DEFINITIONS.
  return()
endif()
set(PYTORCH_FOUND_XPU TRUE)

# xpurt
add_library(torch::xpurt INTERFACE IMPORTED)
set_property(
    TARGET torch::xpurt PROPERTY INTERFACE_INCLUDE_DIRECTORIES
    ${SYCL_INCLUDE_DIR})
set_property(
    TARGET torch::xpurt PROPERTY INTERFACE_LINK_DIRECTORIES
    ${SYCL_LIBRARY_DIR})
set_property(
    TARGET torch::xpurt PROPERTY INTERFACE_LINK_LIBRARIES
    ${SYCL_LIBRARY})

# setting xpu arch flags
torch_xpu_get_arch_list(XPU_ARCH_FLAGS)
# propagate to torch-xpu-ops
set(TORCH_XPU_ARCH_LIST ${XPU_ARCH_FLAGS})

# Ensure USE_XPU is enabled.
list(APPEND XPU_HOST_CXX_DEFINITIONS "USE_XPU")
list(APPEND XPU_HOST_CXX_DEFINITIONS "SYCL_COMPILER_VERSION=${SYCL_COMPILER_VERSION}")

if(DEFINED ENV{XPU_ENABLE_KINETO})
  set(XPU_ENABLE_KINETO $ENV{XPU_ENABLE_KINETO})
else()
  set(XPU_ENABLE_KINETO TRUE)
endif()
