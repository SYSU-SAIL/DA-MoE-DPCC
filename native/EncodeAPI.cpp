//
// Created by Haoran Li on 25-8-13.
//

#include "EncodeAPI.h"

#include "PybindIO.h"

EncodeAPI::EncodeAPI(std::vector<std::string> *file_list, const std::string &save_path, bool training_mode,
                     UInt level_max, UInt max_bounding, UInt spatial_context_len, UInt temporal_context_len,
                     UInt backtrack_depth,
                     bool prefetch_enable) : file_list(file_list),
                                             save_path(save_path),
                                             level_max(level_max),
                                             max_bounding(max_bounding),
                                             spatial_context_len(spatial_context_len),
                                             temporal_context_len(temporal_context_len),
                                             backtrack_depth(backtrack_depth),
                                             training_mode(training_mode),
                                             prefetch_enable(prefetch_enable) {
    oct_context = new OctContext(file_list, save_path, training_mode, level_max, max_bounding, spatial_context_len,
                                 temporal_context_len, backtrack_depth, prefetch_enable);
}

EncodeAPI::~EncodeAPI() {
    delete oct_context;
    delete file_list;
}

py::object EncodeAPI::getNextContext(bool copy) const {
    auto result = oct_context->getNextBatchInFrameParallelism();
    auto py_first = pyio::row_tensor_vector_to_list(std::get<0>(result), copy);
    auto py_second = pyio::row_tensor_vector_to_list(std::get<1>(result), copy);
    auto py_third = pyio::vector_to_pylist(std::get<2>(result)); // 可拷贝可移动
    return py::make_tuple(py_first, py_second, py_third);
}

py::object EncodeAPI::getNextContextSafe(const bool copy) const {
    try {
        return getNextContext(copy);
    } catch (const std::exception &e) {
        std::cerr << "[WARN] getNextContext exception: "
                << e.what() << std::endl;

        py::list context;
        py::list spatial_mask;
        py::list refer_context;
        py::list temporal_mask;

        context.append(empty_tensor_like_context());
        spatial_mask.append(empty_tensor_like_context());
        refer_context.append(empty_tensor_like_context());
        temporal_mask.append(empty_tensor_like_context());

        return py::make_tuple(
            context,
            spatial_mask,
            refer_context,
            temporal_mask
        );
    }
}
