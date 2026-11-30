//
// Created by Haoran Li on 25-8-13.
//
#include "DecodeAPI.h"
#include "EncodeAPI.h"
#include <pybind11/stl.h>

PYBIND11_MODULE(DEC_PCCX_PY, m) {
    py::class_<EncodeAPI>(m, "EncodeAPI")
            // ✅ 构造函数绑定（通过 lambda 包装）
            .def(py::init([](const std::vector<std::string> &file_list,
                             const std::string &save_path,
                             bool training_mode,
                             UInt level_max,
                             UInt max_bounding,
                             UInt spatial_context_len,
                             UInt temporal_context_len,
                             UInt backtrack_depth,
                             bool prefetch_enable) {
                     auto *vec_ptr = new std::vector<std::string>(file_list);
                     return std::make_unique<EncodeAPI>(vec_ptr, save_path, training_mode, level_max,
                                                        max_bounding, spatial_context_len,
                                                        temporal_context_len, backtrack_depth,
                                                        prefetch_enable);
                 }),
                 py::arg("file_list"),
                 py::arg("save_path"),
                 py::arg("training_mode") = false,
                 py::arg("level_max") = 12,
                 py::arg("max_bounding") = 131072,
                 py::arg("spatial_context_len") = 2048,
                 py::arg("temporal_context_len") = 2048,
                 py::arg("backtrack_depth") = 3,
                 py::arg("prefetch_enable") = true
            )

            // ✅ getNextContext绑定
            .def("getNextContext", &EncodeAPI::getNextContext,
                 py::arg("copy") = true,
                 "Get next context as a Python object (possibly NumPy arrays).")
            .def("getNextContextSafe", &EncodeAPI::getNextContextSafe,
                 py::arg("copy") = true,
                 "Get next context as a Python object (possibly NumPy arrays).");


    // === DecodeAPI 绑定 ===
    py::class_<DecodeAPI>(m, "DecodeAPI")
            .def(py::init([](const std::vector<std::string> &file_list,
                             const std::string &save_path,
                             UInt level_max,
                             UInt max_bounding,
                             UInt spatial_context_len,
                             UInt temporal_context_len,
                             UInt backtrack_depth) {
                     auto *file_vec = new std::vector<std::string>(file_list);
                     return std::make_unique<DecodeAPI>(file_vec, save_path,
                                                        level_max, max_bounding,
                                                        spatial_context_len, temporal_context_len,
                                                        backtrack_depth);
                 }),
                 py::arg("file_list"),
                 py::arg("save_path"),
                 py::arg("level_max") = 12,
                 py::arg("max_bounding") = 131072,
                 py::arg("spatial_context_len") = 2048,
                 py::arg("temporal_context_len") = 2048,
                 py::arg("backtrack_depth") = 3
            )
            .def("decodeNextBatch", &DecodeAPI::decodeNextBatch, py::arg("occupancy_batch"))
            .def("endBatchInput", &DecodeAPI::endBatchInput)
            .def("getNextContext", &DecodeAPI::getNextContext, py::arg("copy") = true);
}
