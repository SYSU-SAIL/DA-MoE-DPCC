#pragma once

#include <vector>
#include <queue>
#include <unsupported/Eigen/CXX11/Tensor>
#include "TComOctree.h"
#include "Type.h"

class OctreeDeserializer
{
public:
    struct Context
    {
        std::queue<TComOctreeNode> fifo;
        UInt nodeSizeLog2 = 0;
        UInt currentLevel = 0;
        UInt nodeidCounter = 1;
        bool initialized = false;
        UInt nodeHasOccupied = 0;
        // 批次解码相关状态
        UInt currentLevelRemainSize = 0;
        UInt currentLevelProcessedSize = 0;
    };


    OctreeDeserializer(UInt totalNode, UInt max_bounding = 131072, UInt level = 16, UInt K = 3);
    ~OctreeDeserializer();

    void deserializeNextBatch(
        const std::vector<UInt>& occupancyBatch
    );

    UInt K;
    UInt level_limit = 14;
    UInt totalNodeEstimate;
    Tensor3dRowMajor* contextTensor;
    UInt rootNodeSizeLog2;
    Context *context = new Context();
    vector<UInt> *context_level_offset = nullptr;   // 记录每个level其实点的位置
    vector<UInt> *context_level_extent = nullptr;   // 记录每个level的偏移长度
    vector<vector<TComOctreeNode>> *reconstructedOctree = new vector<vector<TComOctreeNode>>;


private:
    void initContext(Context& ctx);
};
