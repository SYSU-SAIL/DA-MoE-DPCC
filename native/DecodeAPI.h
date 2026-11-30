//
// Created by 33031 on 25-8-20.
//

#ifndef DECODEAPI_H
#define DECODEAPI_H
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "OctDecontext.h"
#include "TypeDef.h"

namespace py = pybind11;

class DecodeAPI {
public:
    DecodeAPI(std::vector<std::string> *file_list,
              const std::string& save_path,
              UInt level_max = 12,
              UInt max_bounding = 131072,
              UInt spatial_context_len = 2048,
              UInt temporal_context_len = 2048,
              UInt backtrack_depth = 3);

    ~DecodeAPI();

    std::vector<std::string> *file_list;
    std::string save_path;
    UInt level_max;
    UInt max_bounding;
    UInt spatial_context_len;
    UInt temporal_context_len;
    UInt backtrack_depth;

    void decodeNextBatch(const std::vector<UInt> &occupancy_batch) const;

    void endBatchInput() const;

    py::object getNextContext(bool copy = true) const;

private:
    OctDecontext *oct_decontext;
};


#endif //DECODEAPI_H
