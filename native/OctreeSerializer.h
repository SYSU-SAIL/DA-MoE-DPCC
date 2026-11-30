//
// Created by 33031 on 25-7-17.
//

#ifndef OCTREESERIALIZER_H
#define OCTREESERIALIZER_H
#include <iostream>
#include <algorithm>
// #include <pybind11/numpy.h>
// #include <pybind11/embed.h>
#include <unsupported/Eigen/CXX11/Tensor>
#include "HighLevelSyntax.h"
#include "TComOctree.h"
#include "TComPointCloud.h"
#include "Type.h"


// namespace py = pybind11;

class OctreeSerializer {
public:
    OctreeSerializer(TComPointCloud *pointCloudOrg, HighLevelSyntax *hls);
    OctreeSerializer(TComPointCloud *pointCloudOrg, UInt level, UInt max_bounding);
    ~OctreeSerializer();

    vector<UInt> *occupancySeq = new vector<UInt>; // 占用码序列
    vector<vector<TComOctreeNode> > *octree = new vector<vector<TComOctreeNode> >; // 八叉树节点对象序列
    // py::array_t<UInt> *contextSeq = nullptr;
    Tensor3dRowMajor *contextTensor = nullptr;
    UInt level_limit = 14;
    UInt rebuild_node_num = 0; //解码时需要构建的序列长度
    UInt byte_num = 0; //节点占用的字节长度
    vector<UInt> *context_level_offset = nullptr;   // 记录每个level其实点的位置
    vector<UInt> *context_level_extent = nullptr;   // 记录每个level的偏移长度
    Int constructTree();

    void genParentSeq(UInt K);

private:
    TComPointCloud *pointCloudOrg = nullptr;
    HighLevelSyntax *hls =nullptr;
    UInt max_bounding;
    Void treePartition(const TComOctreeNode &cCurrentNode, const UInt &childNodeSizeLog2,
                       vector<UInt> *childPointIdx);
};


#endif //OCTREESERIALIZER_H
