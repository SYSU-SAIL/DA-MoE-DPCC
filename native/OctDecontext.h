//
// Created by 33031 on 25-9-16.
//

#ifndef OCTDECONTEXT_H
#define OCTDECONTEXT_H
#include "common/lz4.h"
#include "OctreeDeserializer.h"


class OctDecontext {
public:
    struct OctreeDecFile {
        OctreeDeserializer *octree_deserializer;

        explicit OctreeDecFile(const UInt file_index, UInt totalNode, const UInt level = 12,
                               const UInt max_bounding = 131072, UInt K = 3) : file_index(file_index) {
            octree_deserializer = new OctreeDeserializer(totalNode, max_bounding, level, K);
        }

        UInt octree_next_context_index = 0;
        UInt current_decoded_max_level = 0;
        UInt next_checkout_max_level = 0;
        UInt wait_refer_index = 0;
        UInt cause_start_index = 0;
        UInt file_index;
        UInt rebuild_node_num = 0;
        UInt byte_num = 0;
        UInt ed_byte_num = 0; //MoE推理部分的长度
        UInt can_refer_level = 0;

        ~OctreeDecFile() {
            // 析构时释放内存
            delete octree_deserializer;
        }
    };

    OctDecontext(std::vector<std::string> *file_list,
                 std::string save_path,
                 UInt level_max = 12,
                 UInt max_bounding = 131072,
                 UInt spatial_context_len = 2048,
                 UInt temporal_context_len = 2048,
                 UInt backtrack_depth = 3);

    std::vector<std::string> *file_list;
    std::string save_path;
    UInt level_max;
    UInt max_bounding;
    UInt spatial_context_len;
    UInt temporal_context_len;
    UInt backtrack_depth;
    UInt decode_file_count = 0;
    UInt next_ply_file_index = 0;
    std::deque<std::unique_ptr<OctreeDecFile> > octree_dec_files;

    void decontextNextBatch(const vector<UInt> &occupancyBatch);

    void checkOctreeCompleted();

    std::tuple<std::vector<Eigen::TensorMap<Tensor3dRowMajor> >, std::vector<Eigen::TensorMap<Tensor3dRowMajor> >,
        std::vector<UInt>, std::vector<UInt> > getNextBatchInFrameParallelism();

    void endBatchInput();

protected:
    static std::vector<UInt> load_bg(const std::string &filename);

    static std::vector<UInt> load_bg(const std::string &filename, UInt &rebuild_node_num, UInt &byte_num,
                                     UInt &ed_byte_num);

    void insertNextPlyFile(const std::string &file, UInt file_index);

    void popFrontPlyFile();

    static UInt calculateMostSimilarlyReferIndex(const OctreeDecFile *current_octree_file,
                                                 const OctreeDecFile *refer_octree_file);

    //[B,backtrack_depth,spatial_context_len,7]
    Eigen::TensorMap<Tensor3dRowMajor> getNextCurrentContext(OctreeDecFile *current_octree_file);

    Eigen::TensorMap<Tensor3dRowMajor> getNextReferContext(const OctreeDecFile *refer_octree_file,
                                                           UInt refer_index);

    size_t next_dec_file_index = 1;

    bool saveDecodedPosition(const std::string &file_path, OctreeDecFile *octree_dec_file) const;

    std::string getSavedFileName(UInt index);

    void ensureDir(const std::string &path);
};


#endif //OCTDECONTEXT_H
