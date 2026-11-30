//
// Created by 33031 on 25-8-20.
//

#ifndef PYBINDIO_H
#define PYBINDIO_H
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <unsupported/Eigen/CXX11/Tensor>
#include <array>
#include "TypeDef.h"


namespace py = pybind11;

namespace pyio {
    template<typename TensorType>
    py::array tensor_to_numpy(TensorType &tensor) {
        constexpr int N = TensorType::NumIndices; // 自动推断维度

        static_assert(N > 0, "Tensor dimension must be positive");

        // 形状
        std::array<ssize_t, N> shape;
        for (int i = 0; i < N; ++i) {
            shape[i] = tensor.dimension(i);
        }

        // 步长（Row-major 假设）
        std::array<ssize_t, N> strides;
        ssize_t stride = sizeof(UInt);
        for (int i = 0; i < N; ++i) {
            strides[i] = stride;
            stride *= shape[i];
        }

        // 生命周期管理
        auto capsule = py::capsule(tensor.data(), [](void * /*f*/) {
            // 如果 tensor 内存是自己分配的，可以在这里 delete
        });

        // 创建 numpy 数组（零拷贝）
        return py::array(
            py::buffer_info(
                tensor.data(), // 数据指针
                sizeof(UInt), // 单个元素大小
                py::format_descriptor<UInt>::format(), // numpy dtype
                N, // 维度数
                shape, // 形状
                strides
            ), // 步长
            capsule // 生命周期管理
        );
    }

    template<typename TensorType>
    py::array row_tensor_to_numpy(TensorType &tensor, bool copy = false) {
        constexpr int N = TensorType::NumIndices;
        static_assert(N > 0, "Tensor dimension must be positive");

        std::array<ssize_t, N> shape;
        for (int i = 0; i < N; ++i)
            shape[i] = tensor.dimension(i);

        // === RowMajor 步长计算 ===
        std::array<ssize_t, N> strides;
        ssize_t stride = sizeof(UInt);
        for (int i = N - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= shape[i];
        }

        if (copy) {
            // ✅ 深拷贝版本
            py::array arr(
                py::buffer_info(
                    nullptr, // data=null，NumPy 会分配新内存
                    sizeof(UInt), // 元素大小
                    py::format_descriptor<UInt>::format(), // 数据类型
                    N, // 维度
                    shape, // 形状
                    strides // 步长
                )
            );
            // 拷贝数据
            std::memcpy(arr.mutable_data(), tensor.data(), sizeof(UInt) * tensor.size());
            return arr;
        } else {
            // ✅ 零拷贝版本（共享内存，tensor需保持有效）
            auto capsule = py::capsule(tensor.data(), [](void * /*f*/) {
                // 不 delete，由 C++ 管理内存
            });

            return py::array(
                py::buffer_info(
                    tensor.data(),
                    sizeof(UInt),
                    py::format_descriptor<UInt>::format(),
                    N,
                    shape,
                    strides
                ),
                capsule
            );
        }
    }

    // === 将 vector<TensorMap> 转换为 Python list[np.ndarray] ===
    template<typename TensorType>
    py::list row_tensor_vector_to_list(std::vector<Eigen::TensorMap<TensorType> > &vec, bool copy = false) {
        py::list py_list;
        for (auto &tensor: vec)
            py_list.append(row_tensor_to_numpy(tensor, copy));
        return py_list;
    }

    template <typename T>
        py::list vector_to_pylist(const std::vector<T> &vec) {
        py::list py_list;
        // py_list.reserve(vec.size());   // 可选：加速
        for (const auto v : vec) {
            py_list.append(v);
        }
        return py_list;
    }
} // pyio

#endif //PYBINDIO_H
