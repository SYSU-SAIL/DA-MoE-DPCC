//
// Created by Haoran Li on 25-8-13.
//

#ifndef ENCODEAPI_H
#define ENCODEAPI_H
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>

#include "OctContext.h"
#include "TypeDef.h"

namespace py = pybind11;

class EncodeAPI {
public:
    EncodeAPI(std::vector<std::string> *file_list, const std::string &save_path, bool training_mode = false,
              UInt level_max = 12, UInt max_bounding = 131072, UInt spatial_context_len = 2048,
              UInt temporal_context_len = 2048, UInt backtrack_depth = 3, bool prefetch_enable = true);

    ~EncodeAPI();

    std::vector<std::string> *file_list;
    std::string save_path;
    UInt level_max;
    UInt max_bounding;
    UInt spatial_context_len;
    UInt temporal_context_len;
    UInt backtrack_depth;
    UInt next_ply_file_index = 0;
    bool training_mode = false;
    bool prefetch_enable = false;

    py::object getNextContext(bool copy = true) const;

    py::object getNextContextSafe(bool copy = true) const;

private:
    OctContext *oct_context;

    static py::array empty_tensor_like_context() {
        // 假设 context[0] 原本是 2D: [len, feat]
        return py::array_t<float>(
            std::vector<py::ssize_t>{0, 0, 0}
        );
    }
};

#endif //ENCODEAPI_H
