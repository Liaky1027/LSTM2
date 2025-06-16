# CMakeList.txt: onnx_test 的 CMake 项目，在此处包括源代码并定义
# 项目特定的逻辑。
#
cmake_minimum_required (VERSION 3.8)

project ("onnx_test")

# 将源代码添加到此项目的可执行文件。
add_executable (onnx_test "onnx_test.cpp" "onnx_test.h")

if (CMAKE_VERSION VERSION_GREATER 3.12)
  set_property(TARGET onnx_test PROPERTY CXX_STANDARD 14)
endif()


include_directories("/home/fwt/ort/onnxruntime-linux-x64-gpu-1.16.3/include")

link_directories("/home/fwt/ort/onnxruntime-linux-x64-gpu-1.16.3/lib")

link_libraries("/home/fwt/ort/onnxruntime-linux-x64-gpu-1.16.3/lib")

target_link_libraries(onnx_test /home/fwt/ort/onnxruntime-linux-x64-gpu-1.16.3/lib/libonnxruntime.so
)
# TODO: 如有需要，请添加测试并安装目标。
