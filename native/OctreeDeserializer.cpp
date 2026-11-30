#include "OctreeDeserializer.h"

OctreeDeserializer::OctreeDeserializer(UInt totalNode, UInt max_bounding, UInt level, UInt K): K(K), level_limit(level),
    totalNodeEstimate(totalNode)
{
    rootNodeSizeLog2 = ceilLog2(max_bounding);
    contextTensor = new Tensor3dRowMajor(totalNode, K, 7);
    context_level_offset = new vector<UInt>();
    context_level_extent = new vector<UInt>();
}

OctreeDeserializer::~OctreeDeserializer()
{
    delete contextTensor;
    delete reconstructedOctree;
    delete context_level_offset;
    delete context_level_extent;
    delete context;
}

void OctreeDeserializer::initContext(
    Context& ctx
)
{
    ctx.fifo = std::queue<TComOctreeNode>();
    ctx.nodeSizeLog2 = rootNodeSizeLog2;
    ctx.currentLevel = 0;
    ctx.nodeidCounter = 1;
    ctx.initialized = true;
}

void OctreeDeserializer::deserializeNextBatch(
    const std::vector<UInt>& occupancyBatch
)

{
    auto& reconstructed_octree = *reconstructedOctree;
    auto& context_tensor = *contextTensor;
    auto& ctx = *context;
    if (!ctx.initialized)
    {
        initContext(ctx);

        reconstructed_octree.clear();
        reconstructed_octree.resize(1);

        TComOctreeNode root;
        root.nodeid = ctx.nodeidCounter;
        root.pos = {0, 0, 0};

        reconstructed_octree.at(0).push_back(root);
        ctx.fifo.push(root);
        context_level_offset->push_back(0);
        context_level_extent->push_back(1);


        // 写入 root 节点 contextTensor
        context_tensor.setZero();
        // context_tensor.chip(1, 2).setConstant(255); // 设置为无效值
        context_tensor(root.nodeid - 1, K - 1, 0) = root.nodeid;
        context_tensor(root.nodeid - 1, K - 1, 1) = root.oct;
        context_tensor(root.nodeid - 1, K - 1, 2) = 1; // Level 1
        context_tensor(root.nodeid - 1, K - 1, 3) = root.octant;
        context_tensor(root.nodeid - 1, K - 1, 4) = root.pos[0];
        context_tensor(root.nodeid - 1, K - 1, 5) = root.pos[1];
        context_tensor(root.nodeid - 1, K - 1, 6) = root.pos[2];
    }

    UInt occupancyIdx = 0;

    while (occupancyIdx < occupancyBatch.size() && !ctx.fifo.empty())
    {
        UInt currentLevelSize;
        if (ctx.currentLevelRemainSize > 0)
        {
            currentLevelSize = ctx.currentLevelRemainSize;
        }
        else
        {
            currentLevelSize = ctx.fifo.size();
            context_level_offset->push_back(ctx.nodeidCounter);
        }
        UInt childSizeLog2 = ctx.nodeSizeLog2 - 1;

        if (ctx.currentLevel + 2 > reconstructed_octree.size())
        {
            reconstructed_octree.resize(ctx.currentLevel + 2);
        }

        for (UInt i = 0; i < currentLevelSize; i++)
        {
            ctx.currentLevelRemainSize = currentLevelSize - i;
            if (occupancyIdx >= occupancyBatch.size())
            {
                return;
            }
            TComOctreeNode parent = ctx.fifo.front();
            ctx.fifo.pop();

            UInt occ = occupancyBatch[occupancyIdx++];
            auto hasOccupied = ctx.nodeHasOccupied++;
            context_tensor(hasOccupied, K - 1, 1) = occ;

            for (UInt octant = 0; octant < 8; ++octant)
            {
                if ((occ >> octant) & 1)
                {
                    TComOctreeNode child;
                    child.nodeid = ++ctx.nodeidCounter;
                    child.parent = parent.nodeid;
                    child.octant = octant + 1;
                    child.oct = 0;
                    child.pos[0] = parent.pos[0] + ((octant & 4) ? (1 << childSizeLog2) : 0);
                    child.pos[1] = parent.pos[1] + ((octant & 2) ? (1 << childSizeLog2) : 0);
                    child.pos[2] = parent.pos[2] + ((octant & 1) ? (1 << childSizeLog2) : 0);

                    reconstructed_octree.at(ctx.currentLevel + 1).push_back(child);
                    ctx.fifo.push(child);

                    // ==== 写入 contextTensor ====
                    UInt idx = child.nodeid - 1;
                    context_tensor(idx, K - 1, 0) = child.nodeid;
                    context_tensor(idx, K - 1, 1) = child.oct;
                    context_tensor(idx, K - 1, 2) = ctx.currentLevel + 2; // Level 是从 1 开始
                    context_tensor(idx, K - 1, 3) = child.octant;
                    context_tensor(idx, K - 1, 4) = child.pos[0];
                    context_tensor(idx, K - 1, 5) = child.pos[1];
                    context_tensor(idx, K - 1, 6) = child.pos[2];

                    if (child.parent > 0)
                    {
                        Eigen::array<Eigen::Index, 3> offset_src = {child.parent - 1, 1, 0};
                        Eigen::array<Eigen::Index, 3> extent = {1, K - 1, 7};
                        Eigen::array<Eigen::Index, 3> offset_dst = {idx, 0, 0};
                        context_tensor.slice(offset_dst, extent) = context_tensor.slice(offset_src, extent);
                    }
                }
            }
        }
        UInt currentLevelBegin = context_level_offset->back();
        context_level_extent->push_back(ctx.nodeidCounter - currentLevelBegin);
        ctx.currentLevelRemainSize = 0;
        ctx.nodeSizeLog2--;
        ctx.currentLevel++;
    }
}
