//
// Created by 33031 on 25-7-17.
//

#include "OctreeSerializer.h"
#include <queue>

Void OctreeSerializer::treePartition(const TComOctreeNode &cCurrentNode, const UInt &childNodeSizeLog2,
                                     vector<UInt> *childPointIdx) {
    const auto &pointIdx = cCurrentNode.pointIdx;
    const auto bitMask = 1 << childNodeSizeLog2;

    for (auto idx: pointIdx) {
        const auto &pos = (*pointCloudOrg)[idx];
        Int childNodeIdx = (!!(Int(pos[0]) & bitMask)) << 2;
        childNodeIdx |= (!!(Int(pos[1]) & bitMask)) << 1;
        childNodeIdx |= (!!(Int(pos[2]) & bitMask));
        childPointIdx[childNodeIdx].push_back(idx);
    }
}

OctreeSerializer::OctreeSerializer(TComPointCloud *pointCloudOrg, HighLevelSyntax *hls): pointCloudOrg(pointCloudOrg),
    hls(hls) {
    max_bounding = std::max({
        1U, hls->sps.geomBoundingBoxSize[0], hls->sps.geomBoundingBoxSize[1],
        hls->sps.geomBoundingBoxSize[2]
    });
}

OctreeSerializer::OctreeSerializer(TComPointCloud *pointCloudOrg, UInt level,
                                   UInt max_bounding): pointCloudOrg(pointCloudOrg), level_limit(level),
                                                       max_bounding(max_bounding) {
}

OctreeSerializer::~OctreeSerializer() {
    delete occupancySeq;
    delete octree;
    // delete contextSeq; // 只在你确保 contextSeq 已被 new 分配过时释放
    delete context_level_offset;
    delete context_level_extent;
    delete contextTensor;
    // 如果你使用 attributeSeq，也记得释放
    // delete attributeSeq;
}

Int OctreeSerializer::constructTree() {
    //vector<int>* Code, vector<vector<TComOctreeNode>>* octree
    //Code
    const TComPointCloud &pcOrg = *pointCloudOrg;
    //TComPointCloud& pcRec = *m_pointCloudRecon;

    queue<TComOctreeNode> fifo;

    TComOctreeNode rootNode;
    rootNode.pos = (UInt) 0;
    for (UInt i = 0; i < pcOrg.getNumPoint(); i++)
        rootNode.pointIdx.push_back(i);
    fifo.push(rootNode);

    // UInt maxBB = std::max({
    //     1U, hls->sps.geomBoundingBoxSize[0], hls->sps.geomBoundingBoxSize[1],
    //     hls->sps.geomBoundingBoxSize[2]
    // });
    UInt nodeSizeLog2 = ceilLog2(max_bounding);
    UInt LevelMax = nodeSizeLog2;
    // 设置 hyper_level，这里多构建一级方便计算解码所需长度
    auto hyper_level = level_limit + 1;
    hyper_level = hyper_level > 0 ? hyper_level : LevelMax;
    // 避免 hyper_level 过长
    hyper_level = hyper_level > LevelMax + 1 ? LevelMax + 1 : hyper_level;
    UInt numNodesInCurrentLevel = 1;
    UInt numNodesInNextLevel = 0;

    UInt nodeid = 1;
    octree->clear();
    octree->resize(hyper_level, vector<TComOctreeNode>());
    occupancySeq->clear();

    for (; !fifo.empty(); fifo.pop()) {
        TComOctreeNode &currentNode = fifo.front();

        if (numNodesInCurrentLevel == 0) ///< check if all nodes in current level are visited
        {
            nodeSizeLog2--;
            numNodesInCurrentLevel = numNodesInNextLevel;
            numNodesInNextLevel = 0;
        }
        numNodesInCurrentLevel--;

        UInt childSizeLog2 = nodeSizeLog2 - 1;
        vector<UInt> childPointIdx[8];
        treePartition(currentNode, childSizeLog2, childPointIdx);

        UInt occupancyCode = 0;
        for (Int i = 0; i < 8; i++) {
            currentNode.childPoint[i] = childPointIdx[i];
            if (!childPointIdx[i].empty())
                occupancyCode |= 1 << i;
        }
        occupancySeq->push_back(occupancyCode);
        currentNode.oct = occupancyCode;
        UInt current_level = LevelMax - nodeSizeLog2;
        octree->at(current_level).push_back(currentNode);

        // 达到指定level退出
        if (current_level + 1 >= hyper_level) {
            continue; // 达到指定层数，不再继续划分
        }

        for (Int i = 0; i < 8; i++) {
            if (childPointIdx[i].empty())
                continue;

            // if (childSizeLog2 == 0) ///< reaching the leaf nodes
            // {
            //     // 这里是最后的叶子节点，默认没有重复点，先注释掉试试
            //     // if (hls->sps.geomRemoveDuplicateFlag) ///< remove duplicate points
            //     // {
            //     //     assert(childPointIdx[i].size() == 1);
            //     //     const auto &idx = childPointIdx[i][0];
            //     // } else ///< keep duplicate points
            //     // {
            //     // }
            //     continue;
            // }

            /// create new child
            fifo.emplace();
            auto &childNode = fifo.back();

            Int x = !!(i & 4);
            Int y = !!(i & 2);
            Int z = !!(i & 1);

            childNode.pos[0] = currentNode.pos[0] + (x << childSizeLog2);
            childNode.pos[1] = currentNode.pos[1] + (y << childSizeLog2);
            childNode.pos[2] = currentNode.pos[2] + (z << childSizeLog2);

            childNode.pointIdx = childPointIdx[i];
            childNode.octant = i + 1;
            childNode.nodeid = ++nodeid;
            childNode.parent = currentNode.nodeid;
            numNodesInNextLevel++;
        }
    }
    octree->at(0).at(0).parent = 0;
    rebuild_node_num = nodeid;
    return 0;
}

void OctreeSerializer::genParentSeq(UInt K) {
    const UInt hyper_level = octree->size();
    const UInt LevelNum = hyper_level - 1;
    const UInt nodeNum = octree->at(LevelNum - 1).back().nodeid;
    context_level_extent = new vector<UInt>();
    context_level_offset = new vector<UInt>();
    auto &level_offset = *context_level_offset;
    auto &level_extent = *context_level_extent;

    contextTensor = new Tensor3dRowMajor(nodeNum, K, static_cast<UInt>(7));
    contextTensor->setZero();
    // contextTensor->chip(1, 2).setConstant(255);
    auto &buf = *contextTensor;

    UInt n = 0;
    for (size_t L = 0; L < LevelNum; L++) {
        level_offset.push_back(n);
        UInt level_count = 0;
#pragma omp parallel for
        for (UInt i = 0; i < octree->at(L).size(); i++) {
            UInt idx = n + i;
            auto node = octree->at(L).at(i);
            buf(idx, K - 1, 0) = node.nodeid;
            buf(idx, K - 1, 1) = node.oct;
            buf(idx, K - 1, 2) = L + 1;
            buf(idx, K - 1, 3) = node.octant;
            buf(idx, K - 1, 4) = node.pos[0];
            buf(idx, K - 1, 5) = node.pos[1];
            buf(idx, K - 1, 6) = node.pos[2];

            if (node.parent > 0) {
                Eigen::array<Eigen::Index, 3> offset_src = {node.parent - 1, 1, 0}; // 从 parent_idx-1 的第1位置开始
                Eigen::array<Eigen::Index, 3> extent = {1, K - 1, 7}; // 取 [1,2] 共2列，全部通道
                Eigen::array<Eigen::Index, 3> offset_dst = {idx, 0, 0};
                buf.slice(offset_dst, extent) = buf.slice(offset_src, extent);
            }
            level_count++;
        }
        level_extent.push_back(level_count);
        n += level_count;
    }
    assert(n == nodeNum);
    byte_num = nodeNum;
}
