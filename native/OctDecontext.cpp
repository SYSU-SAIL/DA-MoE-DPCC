//
// Created by 33031 on 25-9-16.
//

#include "OctDecontext.h"

#include <fstream>
#include <utility>

#include "TComPointCloud.h"
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#else
#include <unistd.h>
#include <sys/stat.h>   // mkdir()
#include <sys/types.h>  // mode_t
#endif

OctDecontext::OctDecontext(std::vector<std::string> *file_list,
                           std::string save_path,
                           UInt level_max,
                           UInt max_bounding,
                           UInt spatial_context_len,
                           UInt temporal_context_len,
                           UInt backtrack_depth): file_list(file_list),
                                                  save_path(std::move(save_path)),
                                                  level_max(level_max),
                                                  max_bounding(max_bounding),
                                                  spatial_context_len(spatial_context_len),
                                                  temporal_context_len(temporal_context_len),
                                                  backtrack_depth(backtrack_depth) {
    UInt first_total_node = 0;
    UInt byte_num = 0;
    UInt ed_byte_num = 0;
    std::vector<UInt> recovered = load_bg(file_list->at(0), first_total_node, byte_num, ed_byte_num);
    auto first_dec_file = std::make_unique<
        OctreeDecFile>(0, first_total_node, level_max, max_bounding, backtrack_depth);
    first_dec_file.get()->octree_deserializer->deserializeNextBatch(recovered);
    first_dec_file.get()->current_decoded_max_level = level_max + 1;
    first_dec_file.get()->next_checkout_max_level = level_max + 1;
    first_dec_file.get()->rebuild_node_num = first_total_node;
    first_dec_file.get()->byte_num = byte_num;
    first_dec_file.get()->ed_byte_num = ed_byte_num;
    first_dec_file.get()->wait_refer_index = byte_num - 1;
    first_dec_file.get()->can_refer_level = level_max;
    octree_dec_files.push_back(std::move(first_dec_file));

    for (next_ply_file_index = 1; next_ply_file_index < level_max + 2 && next_ply_file_index < file_list->size();
         next_ply_file_index++) {
        insertNextPlyFile(file_list->at(next_ply_file_index), next_ply_file_index);
    }
}

void OctDecontext::decontextNextBatch(const vector<UInt> &occupancyBatch) {
    UInt batch_size = occupancyBatch.size();
    //通常情况下，队列第一个已经完成解码

    auto &current_dec_file = *(octree_dec_files[next_dec_file_index]);
    auto &refer_dec_file = *(octree_dec_files[next_dec_file_index - 1]);
    if (current_dec_file.current_decoded_max_level < refer_dec_file.current_decoded_max_level - 1 || current_dec_file.
        current_decoded_max_level == level_max) {
        // 使用每一个层级作为分界点，层级间减 1方便作为阶梯，多文件逐级编码
        current_dec_file.octree_deserializer->deserializeNextBatch(occupancyBatch);
        // current_dec_file.wait_refer_index += batch_size;
        // current_dec_file.octree_next_context_index += batch_size;

        auto has_occupy_index = current_dec_file.octree_deserializer->context->nodeHasOccupied;
        auto &decode_buf = *(current_dec_file.octree_deserializer->contextTensor);
        auto current_decoded_max_level = decode_buf(has_occupy_index, backtrack_depth - 1, 2);
        auto next_decode_level = decode_buf(has_occupy_index + 1, backtrack_depth - 1, 2);
        // 因为最后一个是clip的，所以预读一位确定是不是结束了
        if (next_decode_level == level_max + 1) {
            current_decoded_max_level = level_max + 1;
        }

        // 发生了跳级，当前解码完成
        if (current_decoded_max_level != current_dec_file.current_decoded_max_level) {
            current_dec_file.current_decoded_max_level = current_decoded_max_level;
            next_dec_file_index += 1;
            if (next_dec_file_index < octree_dec_files.size()) {
                auto &next_dec_file = *(octree_dec_files[next_dec_file_index]);
                auto &next_refer_dec_file = *(octree_dec_files[next_dec_file_index - 1]);
                // 下个轮不到解码，将索引跳回去
                if (next_dec_file.current_decoded_max_level >= next_refer_dec_file.current_decoded_max_level - 1) {
                    next_dec_file_index = 1;
                }
            } else {
                next_dec_file_index = 1; //超长了也跳回去
            }
        }
    } else {
        throw std::runtime_error("decontextNextBatch order has something wrong.");
    }
}

void OctDecontext::checkOctreeCompleted() {
    //需要考虑一下数据弹出放在这里还是下面
    if (octree_dec_files.size() > 1) {
        // 如果第二个已经完成解码，那第一个就不需要了
        if (octree_dec_files[1]->current_decoded_max_level == level_max + 1) {
            popFrontPlyFile();
            if (next_ply_file_index < file_list->size()) {
                insertNextPlyFile(file_list->at(next_ply_file_index), next_ply_file_index);
                next_ply_file_index++;
            }
        }
    } else if (octree_dec_files.size() > 0) {
        popFrontPlyFile();
    }
}

std::tuple<std::vector<Eigen::TensorMap<Tensor3dRowMajor> >, std::vector<Eigen::TensorMap<Tensor3dRowMajor> >,
    std::vector<UInt>, std::vector<UInt> >
OctDecontext::getNextBatchInFrameParallelism() {
    std::vector<Eigen::TensorMap<Tensor3dRowMajor> > batch_context;
    std::vector<Eigen::TensorMap<Tensor3dRowMajor> > batch_refer_context;
    std::vector<UInt> batch_file_index;
    std::vector<UInt> batch_ed_byte_num;
    // The sole remaining tree is complete and no longer needed as a reference.
    if (octree_dec_files.size() == 1) {
        popFrontPlyFile();
    }
    //通常情况下，队列第一个已经完成解码
    for (size_t i = 1; i < octree_dec_files.size(); i++) {
        auto &current_dec_file = *(octree_dec_files[i]);
        auto &refer_dec_file = *(octree_dec_files[i - 1]);
        // 在此被访问到level越界的，说明最后一层编码完成
        if (current_dec_file.next_checkout_max_level > level_max) {
            current_dec_file.can_refer_level = level_max;
        }
        if (current_dec_file.next_checkout_max_level < refer_dec_file.next_checkout_max_level - 1 ||
            current_dec_file.next_checkout_max_level == level_max) {
            // 使用每一个层级作为分界点，层级间减 1方便作为阶梯，多文件逐级编码
            auto record_current_checkout_max_level = current_dec_file.next_checkout_max_level;
            while (record_current_checkout_max_level == current_dec_file.next_checkout_max_level) {
                auto context_slice = getNextCurrentContext(&current_dec_file);
                UInt refer_index = calculateMostSimilarlyReferIndex(&current_dec_file, &refer_dec_file);
                auto refer_context_slice = getNextReferContext(&refer_dec_file, refer_index);
                if (context_slice.size() > 0) {
                    batch_context.push_back(context_slice);
                    batch_refer_context.push_back(refer_context_slice);
                    batch_file_index.push_back(current_dec_file.file_index);
                    batch_ed_byte_num.push_back(current_dec_file.ed_byte_num);
                }
            }
        }
    }
    return {batch_context, batch_refer_context, batch_file_index, batch_ed_byte_num};
}

void OctDecontext::endBatchInput() {
    checkOctreeCompleted();
    next_dec_file_index = 1;
}

std::vector<UInt> OctDecontext::load_bg(const std::string &filename) {
    std::ifstream ifs(filename, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open " + filename + " for reading");
    }

    // 获取文件大小
    std::streamsize size = ifs.tellg();
    if (size <= 0) {
        throw std::runtime_error("File " + filename + " is empty or invalid");
    }
    ifs.seekg(0, std::ios::beg);

    // 读取全部字节
    std::vector<uint8_t> buf(size);
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), size)) {
        throw std::runtime_error("Failed to read " + filename);
    }

    // 转换为 UInt，并恢复保存时减去的 1
    std::vector<UInt> values(buf.size());
    std::transform(buf.begin(), buf.end(), values.begin(), [](uint8_t v) -> UInt {
        return static_cast<UInt>(v) + 1;
    });

    return values;
}

std::vector<UInt> OctDecontext::load_bg(const std::string &filename, UInt &rebuild_node_num, UInt &byte_num,
                                        UInt &ed_byte_num) {
    std::ifstream ifs(filename, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open " + filename + " for reading");
    }

    std::streamsize size = ifs.tellg();
    if (size <= 8) {
        throw std::runtime_error("File " + filename + " is too small");
    }
    ifs.seekg(0, std::ios::beg);

    // ===== 新增：读取 64-bit header =====
    uint32_t header[2];
    if (!ifs.read(reinterpret_cast<char *>(header), sizeof(header))) {
        throw std::runtime_error("Failed to read header from " + filename);
    }

    rebuild_node_num = static_cast<UInt>(header[0]);
    byte_num = static_cast<UInt>(header[1]);

    /* ===== 新增：读取压缩元信息 ===== */
    uint32_t original_size = 0;
    uint32_t compressed_size = 0;

    if (!ifs.read(reinterpret_cast<char *>(&original_size), sizeof(uint32_t)) ||
        !ifs.read(reinterpret_cast<char *>(&compressed_size), sizeof(uint32_t))) {
        throw std::runtime_error("Failed to read compression info from " + filename);
        }

    /* ===== 读取压缩数据 ===== */
    std::vector<char> compressed(compressed_size);
    if (!ifs.read(compressed.data(), compressed_size)) {
        throw std::runtime_error("Failed to read compressed payload from " + filename);
    }

    /* ===== LZ4 解压 ===== */
    std::vector<uint8_t> buf(original_size);
    int ret = LZ4_decompress_safe(
        compressed.data(),
        reinterpret_cast<char *>(buf.data()),
        compressed_size,
        original_size
    );

    if (ret < 0) {
        throw std::runtime_error("LZ4 decompression failed for " + filename);
    }

    // ===== 读取剩余 values =====
    ed_byte_num = byte_num - static_cast<UInt>(original_size);
    std::vector<UInt> values(buf.size());
    std::transform(buf.begin(), buf.end(), values.begin(),
                   [](uint8_t v) -> UInt {
                       return static_cast<UInt>(v) + 1;
                   });

    return values;
}


void OctDecontext::insertNextPlyFile(const std::string &file, UInt file_index) {
    UInt rebuild_node_num = 0;
    UInt byte_num = 0;
    UInt ed_byte_num = 0;
    const std::vector<UInt> recovered = load_bg(file, rebuild_node_num, byte_num, ed_byte_num);
    auto dec_file = std::make_unique<OctreeDecFile>(file_index, rebuild_node_num, level_max, max_bounding,
                                                    backtrack_depth);
    UInt decode_len = recovered.size();
    dec_file->octree_deserializer->deserializeNextBatch(recovered);
    auto &dec_buf = *(dec_file->octree_deserializer->contextTensor);
    dec_file->wait_refer_index = decode_len - 1;
    dec_file->cause_start_index = decode_len;
    dec_file->octree_next_context_index = decode_len;
    dec_file->rebuild_node_num = rebuild_node_num;
    dec_file->byte_num = byte_num;
    dec_file->ed_byte_num = ed_byte_num;
    dec_file->next_checkout_max_level = dec_buf(decode_len, backtrack_depth - 1, 2);
    dec_file->current_decoded_max_level = dec_buf(decode_len, backtrack_depth - 1, 2);
    octree_dec_files.push_back(std::move(dec_file));
}

void OctDecontext::popFrontPlyFile() {
    if (next_dec_file_index != 1) {
        next_dec_file_index--;
    }
    if (!octree_dec_files.empty()) {
        // auto &octree_dec_file = *(octree_dec_files[0]);
        // 🔑 第一步：把 unique_ptr 移出来，生命周期独立
        std::unique_ptr<OctreeDecFile> octree_dec_file =
            std::move(octree_dec_files.front());

        // 🔑 第二步：从队列中移除（此时队列不再持有它）
        octree_dec_files.pop_front();
        auto save_file_name = getSavedFileName(octree_dec_file->file_index);
        // std::cout << "----------------" << save_file_name << "----------------" << std::endl;
        saveDecodedPosition(save_file_name, octree_dec_file.get());
        // octree_dec_files.pop_front(); // unique_ptr 会自动析构释放 OctreeFile
    }
}

UInt OctDecontext::calculateMostSimilarlyReferIndex(const OctreeDecFile *current_octree_file,
                                                    const OctreeDecFile *refer_octree_file) {
    auto &current_buf = *(current_octree_file->octree_deserializer->contextTensor);
    UInt current_level = current_buf(current_octree_file->wait_refer_index, current_buf.dimension(1) - 1, 2);
    Eigen::array<Eigen::Index, 3> curr_offsets = {
        current_octree_file->wait_refer_index, current_buf.dimension(1) - 1, 4
    };
    Eigen::array<Eigen::Index, 3> curr_extents = {1, 1, 3};
    TensorFloat2DRowMajor curr_pos = current_buf.slice(curr_offsets, curr_extents).reshape(
        Eigen::array<Eigen::Index, 2>{1, 3}).cast<float>();


    auto &reference_buf = *(refer_octree_file->octree_deserializer->contextTensor);
    vector<UInt> &reference_offset = *(refer_octree_file->octree_deserializer->context_level_offset);
    vector<UInt> &reference_extent = *(refer_octree_file->octree_deserializer->context_level_extent);

    UInt start_refer_idx = reference_offset[current_level - 1];
    UInt extent = reference_extent[current_level - 1];

    Eigen::array<Eigen::Index, 3> refer_offsets = {start_refer_idx, reference_buf.dimension(1) - 1, 4};
    Eigen::array<Eigen::Index, 3> refer_extents = {extent, 1, 3};
    TensorFloat2DRowMajor refer_pos = reference_buf.slice(refer_offsets, refer_extents).reshape(
        Eigen::array<Eigen::Index, 2>{extent, 3}).cast<float>();

    TensorFloat2DRowMajor curr_pos_broadcast = curr_pos.broadcast(Eigen::array<Eigen::Index, 2>{extent, 1}).eval();

    // Step 3: 计算L1距离
    TensorFloat1DRowMajor dists = (refer_pos - curr_pos_broadcast)
            .abs()
            .mean(Eigen::array<int, 1>{1}); // shape: [extent]
    // Step 4: 获取最小距离对应的索引
    Eigen::Tensor<Eigen::Index, 0, Eigen::RowMajor> arg_min_idx = dists.argmin();
    UInt min_idx = static_cast<UInt>(arg_min_idx());
    return start_refer_idx + min_idx;
}

Eigen::TensorMap<Tensor3dRowMajor> OctDecontext::getNextCurrentContext(OctreeDecFile *current_octree_file) {
    auto &current_buf = *(current_octree_file->octree_deserializer->contextTensor);
    const UInt current_total_len = current_buf.dimension(0);

    UInt octree_next_context_index = current_octree_file->octree_next_context_index;

    if (octree_next_context_index >= current_total_len) {
        current_octree_file->next_checkout_max_level = level_max + 1;
        // 返回空的 TensorMap（静态空tensor，保证指针合法）
        static Tensor3dRowMajor empty_tensor(0, 0, 0);
        auto empty_tensormap = Eigen::TensorMap<Tensor3dRowMajor>(empty_tensor.data(), 0, 0, 0);
        return empty_tensormap;
    }

    UInt start, len;
    // 后续调用，这里需要修改，取得的内容应该是当前level中的，如果要跨level，需要进行处理
    auto current_coded_level = current_octree_file->next_checkout_max_level;
    auto current_coded_level_index = current_coded_level - 1;
    auto current_level_start = current_octree_file->octree_deserializer->context_level_offset->at(
        current_coded_level_index);
    auto current_level_extent = current_octree_file->octree_deserializer->context_level_extent->at(
        current_coded_level_index);
    auto current_level_end = current_level_start + current_level_extent;
    len = std::min(spatial_context_len, current_level_end - octree_next_context_index);
    start = octree_next_context_index;
    current_octree_file->octree_next_context_index += len; //记录下一个开始的位置
    current_octree_file->wait_refer_index = octree_next_context_index - 1; //记录需要去检索的参考序列


    // Eigen::array<Eigen::Index, 3> offsets = {
    //     static_cast<Eigen::Index>(start), 0, 0
    // };
    // Eigen::array<Eigen::Index, 3> extents = {
    //     static_cast<Eigen::Index>(len),
    //     current_buf.dimension(1),
    //     current_buf.dimension(2)
    // };
    //
    // // 正常情况：返回一个新分配的 Tensor
    // auto current_view_ptr = std::make_unique<Tensor3dRowMajor>(
    //     current_buf.slice(offsets, extents).eval()
    // );
    // 这里需要保证 refer_buf 的存储是连续的 (row-major/col-major 需要一致)
    UInt *raw_ptr = current_buf.data() + start * current_buf.dimension(1) * current_buf.dimension(2);
    auto current_map = Eigen::TensorMap<Tensor3dRowMajor>(
        raw_ptr,
        len,
        current_buf.dimension(1),
        current_buf.dimension(2)
    );

    if (current_octree_file->octree_next_context_index >= current_total_len) {
        current_octree_file->next_checkout_max_level = level_max + 1;
        current_octree_file->can_refer_level = level_max - 1;
    } else {
        auto try_read_next_level = current_buf(current_octree_file->octree_next_context_index,
                                               current_buf.dimension(1) - 1, 2);
        //如果换级会导致读取不到，所以推断一个
        try_read_next_level = try_read_next_level == 0 ? current_coded_level + 1 : try_read_next_level;
        current_octree_file->next_checkout_max_level = try_read_next_level;
        current_octree_file->can_refer_level = try_read_next_level - 2;
    }
    return current_map;
    // return current_view_ptr;
}

Eigen::TensorMap<Tensor3dRowMajor> OctDecontext::getNextReferContext(
    const OctreeDecFile *refer_octree_file, UInt refer_index) {
    auto &refer_buf = *(refer_octree_file->octree_deserializer->contextTensor);
    // 先初始化起点和长度，之后进行判断
    UInt refer_start = refer_index;
    UInt refer_extent = temporal_context_len;

    // 稍微偏移上下文位置，使得覆盖更广
    const UInt context_len_differ = (temporal_context_len - spatial_context_len) / 2; //求上下文位差，
    refer_start = refer_start > context_len_differ ? refer_start - context_len_differ : 0;

    //计算一下已经解码的长度
    // const auto tmp_next_checkout_max_level = refer_octree_file->next_checkout_max_level;
    // const auto refer_decoded_index = tmp_next_checkout_max_level > level_max
    //                                      ? tmp_next_checkout_max_level - 2
    //                                      : tmp_next_checkout_max_level - 3;
    const auto can_refer_level_index = refer_octree_file->can_refer_level - 1;
    const auto can_refer_len = refer_octree_file->octree_deserializer->context_level_offset->at(
                                   can_refer_level_index)
                               + refer_octree_file->octree_deserializer->context_level_extent->at(
                                   can_refer_level_index);

    // 如果超过长度，取最后 temporal_context_len 长度
    if (refer_start + temporal_context_len > can_refer_len) {
        if (can_refer_len >= temporal_context_len) {
            refer_start = can_refer_len - temporal_context_len;
        } else {
            // 如果总长度都不足 temporal_context_len，就从 0 开始
            refer_extent = can_refer_len;
            refer_start = 0;
        }
    }

    // Eigen::array<Eigen::Index, 3> offsets = {
    //     static_cast<Eigen::Index>(refer_start), 0, 0
    // };
    //
    // Eigen::array<Eigen::Index, 3> extents = {
    //     static_cast<Eigen::Index>(refer_extent),
    //     refer_buf.dimension(1),
    //     refer_buf.dimension(2)
    // };
    //
    // // 正常情况：返回一个新分配的 Tensor
    // auto refer_view_ptr = std::make_unique<Eigen::Tensor<UInt, 3> >(
    //     refer_buf.slice(offsets, extents).eval()
    // );

    UInt start = refer_start;
    UInt extent = refer_extent;

    // 这里需要保证 refer_buf 的存储是连续的 (row-major/col-major 需要一致)
    UInt *raw_ptr = refer_buf.data() + start * refer_buf.dimension(1) * refer_buf.dimension(2);
    auto refer_map = Eigen::TensorMap<Tensor3dRowMajor>(
        raw_ptr,
        extent,
        refer_buf.dimension(1),
        refer_buf.dimension(2)
    );
    return refer_map;

    // return refer_view_ptr;
}

bool OctDecontext::saveDecodedPosition(const std::string &file_path, OctreeDecFile *octree_dec_file) const {
    auto *point_cloud = new TComPointCloud();
    auto &decode_context = *(octree_dec_file->octree_deserializer->contextTensor);

    auto max_level_offset = octree_dec_file->octree_deserializer->context_level_offset->at(level_max);
    auto max_level_extent = octree_dec_file->octree_deserializer->context_level_extent->at(level_max);

    const Eigen::array<Eigen::Index, 3> pos_offsets = {max_level_offset, decode_context.dimension(1) - 1, 4};
    const Eigen::array<Eigen::Index, 3> pos_extent = {max_level_extent, 1, 3};

    const TensorDouble2DRowMajor points = decode_context.slice(pos_offsets, pos_extent).reshape(
        Eigen::DSizes<Eigen::Index, 2>(max_level_extent, 3)).cast<double>().eval();
    point_cloud->setPoints(points);
    const bool save_res = point_cloud->writeToFile(file_path);
    delete point_cloud;
    return save_res;
}

std::string OctDecontext::getSavedFileName(const UInt index) {
    ensureDir(save_path);

    // 格式化文件名
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%06u", index);

    // 拼接路径
    std::string out_file = save_path;
    if (!out_file.empty() && out_file.back() != '/' && out_file.back() != '\\') {
#ifdef _WIN32
        out_file += "\\";
#else
        out_file += "/";
#endif
    }
    out_file += std::string(buf) + ".ply";

    return out_file;
}

void OctDecontext::ensureDir(const std::string &path) {
    if (path.empty()) return;

    std::string tmp;
    for (size_t i = 0; i < path.size(); ++i) {
        char c = path[i];
        tmp += c;

        if (c == '/' || c == '\\' || i == path.size() - 1) {
            if (!tmp.empty() && tmp != "/" && tmp != "\\" && tmp != "." && tmp != "..") {
#ifdef _WIN32
                _mkdir(tmp.c_str()); // Windows
#else
                mkdir(tmp.c_str(), 0755); // Linux/macOS
#endif
            }
        }
    }
}
