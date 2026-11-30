//
// Created by 33031 on 25-8-20.
//

#include "DecodeAPI.h"

#include <utility>

#include "PybindIO.h"

DecodeAPI::DecodeAPI(std::vector<std::string> *file_list, const std::string &save_path, const UInt level_max,
                     const UInt max_bounding, const UInt spatial_context_len, const UInt temporal_context_len,
                     const UInt backtrack_depth): file_list(file_list),
                                                  save_path(save_path),
                                                  level_max(level_max),
                                                  max_bounding(max_bounding),
                                                  spatial_context_len(spatial_context_len),
                                                  temporal_context_len(temporal_context_len),
                                                  backtrack_depth(backtrack_depth) {
    oct_decontext = new OctDecontext(file_list, save_path, level_max, max_bounding, spatial_context_len,
                                     temporal_context_len, backtrack_depth);
}

void DecodeAPI::endBatchInput() const {
    oct_decontext->endBatchInput();
}

py::object DecodeAPI::getNextContext(bool copy) const {
    auto result = oct_decontext->getNextBatchInFrameParallelism();
    auto py_first = pyio::row_tensor_vector_to_list(std::get<0>(result), copy);
    auto py_second = pyio::row_tensor_vector_to_list(std::get<1>(result), copy);
    auto py_third = pyio::vector_to_pylist(std::get<2>(result)); // 可拷贝可移动
    auto py_fourth = pyio::vector_to_pylist(std::get<3>(result));
    return py::make_tuple(py_first, py_second, py_third, py_fourth);
}

DecodeAPI::~DecodeAPI() {
    delete oct_decontext;
    delete file_list;
}

void DecodeAPI::decodeNextBatch(const vector<UInt> &occupancy_batch) const {
    oct_decontext->decontextNextBatch(occupancy_batch);
}
