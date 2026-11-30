//
// Created by 33031 on 25-9-12.
//

#ifndef OCTCONTEXT_H
#define OCTCONTEXT_H
#include <deque>
#include <queue>
#include <string>
#include <vector>

#include "OctreeSerializer.h"
#include "TypeDef.h"
#include "common/lz4.h"

class OctContext {
public:
    struct OctreeFile {
        OctreeSerializer *octree_serializer;
        TComPointCloud *point_cloud;

        explicit OctreeFile(const std::string &file, const UInt file_index, const UInt level = 12,
                            const UInt max_bounding = 131072): file_index(file_index) {
            // 在构造函数里 new 出一个 OctreeSerializer
            point_cloud = new TComPointCloud();
            point_cloud->readFromFile(file);
            octree_serializer = new OctreeSerializer(point_cloud, level, max_bounding);
        }

        UInt octree_next_context_index = 0;
        UInt next_decoded_max_level = 1;
        UInt wait_refer_index = 0;
        UInt cause_start_index = 0;
        UInt file_index;
        UInt can_refer_level = 0;

        ~OctreeFile() {
            // 析构时释放内存
            delete octree_serializer;
            delete point_cloud;
        }
    };

    explicit OctContext(std::vector<std::string> *file_list, const std::string &save_path, bool training_mode = false,
                        UInt level_max = 12,
                        UInt max_bounding = 131072, UInt spatial_context_len = 2048, UInt temporal_context_len = 2048,
                        UInt backtrack_depth = 3, bool prefetch_enable = true);

    ~OctContext();

    std::vector<std::string> *file_list;
    std::string save_path;
    UInt level_max;
    UInt max_bounding;
    UInt spatial_context_len;
    UInt temporal_context_len;
    UInt backtrack_depth;
    UInt next_ply_file_index = 0;
    bool training_mode = false;

    // 当前活跃文件队列
    std::deque<std::unique_ptr<OctreeFile> > octree_files;

    // 缓存队列，延迟销毁（长度固定为3）
    std::deque<std::unique_ptr<OctreeFile> > cached_files;

    std::tuple<std::vector<Eigen::TensorMap<Tensor3dRowMajor> >, std::vector<Eigen::TensorMap<Tensor3dRowMajor> >,
        std::vector<UInt> >
    getNextBatchInFrameParallelism();

private:
    void insertNextPlyFile(const std::string &file, UInt file_index);

    void popFrontPlyFile();

    void calculateStartIndex(OctreeFile *current_octree_file) const;

    static UInt calculateMostSimilarlyReferIndex(const OctreeFile *current_octree_file,
                                                 const OctreeFile *refer_octree_file);

    //[B,backtrack_depth,spatial_context_len,7]

    Eigen::TensorMap<Tensor3dRowMajor> getNextCurrentContext(OctreeFile *current_octree_file);

    Eigen::TensorMap<Tensor3dRowMajor> getNextReferContext(const OctreeFile *refer_octree_file, UInt refer_index);

    std::string saveFile(UInt index, UInt rebuild_node_num, UInt byte_num,
                         const std::vector<uint8_t> &values);

    void ensureDir(const std::string &path);

    // 异步多线程保存
    void asyncSaveFile(UInt file_index, UInt rebuild_node_num, UInt byte_num, std::vector<uint8_t> values);

    std::thread worker;
    queue<std::tuple<UInt, UInt, UInt, std::vector<uint8_t> > > taskQueue;
    std::mutex queueMutex;
    std::condition_variable cv;
    bool stop = false;

    // ===== 新增：预处理线程相关 =====
    bool prefetch_enable = true;
    bool prefetchStop = false;
    std::thread prefetchThread;
    std::deque<std::unique_ptr<OctreeFile> > prefetchQueue;
    std::mutex prefetchMutex;
    std::condition_variable prefetchCv;
    size_t prefetchMaxSize = 3;
    UInt prefetchNextFileIndex = 1;
};


#endif //OCTCONTEXT_H
