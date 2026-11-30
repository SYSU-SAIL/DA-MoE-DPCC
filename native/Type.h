//
// Created by 33031 on 25-9-29.
//

#ifndef TYPE_H
#define TYPE_H
#include "TypeDef.h"
#include <unsupported/Eigen/CXX11/Tensor>
using Tensor3dRowMajor = Eigen::Tensor<UInt, 3, Eigen::RowMajor>;
using TensorFloat2DRowMajor = Eigen::Tensor<float, 2, Eigen::RowMajor>;
using TensorFloat1DRowMajor = Eigen::Tensor<float, 1, Eigen::RowMajor>;
using TensorDouble2DRowMajor = Eigen::Tensor<double, 2, Eigen::RowMajor>;
#endif //TYPE_H
