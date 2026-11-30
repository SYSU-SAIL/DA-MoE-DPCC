//
// Created by 33031 on 25-9-12.
//

#include "OctContext.h"

#include <fstream>

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#else
#include <unistd.h>
#include <sys/stat.h>   // mkdir()
#include <sys/types.h>  // mode_t
#include <pthread.h>
#endif
OctContext::OctContext(std::vector<std::string> *file_list,
                       const std::string &save_path,
                       const bool training_mode,
                       UInt level_max,
                       UInt max_bounding,
                       const UInt spatial_context_len,
                       const UInt temporal_context_len,
                       const UInt backtrack_depth,
                       bool prefetch_enable): file_list(file_list),
                                              save_path(save_path),
                                              level_max(level_max),
                                              max_bounding(max_bounding),
                                              spatial_context_len(spatial_context_len),
                                              temporal_context_len(temporal_context_len),
                                              backtrack_depth(backtrack_depth),
                                              training_mode(training_mode),
                                              prefetch_enable(prefetch_enable) {
    // 把保存文件放在异步多线程中
    worker = std::thread([this]() {
        while (true) {
            std::unique_lock<std::mutex> lock(queueMutex);
            cv.wait(lock, [this]() { return stop || !taskQueue.empty(); });
            if (stop && taskQueue.empty()) break;

            auto task = std::move(taskQueue.front());
            taskQueue.pop();
            lock.unlock();

            saveFile(std::get<0>(task), std::get<1>(task), std::get<2>(task), std::get<3>(task));
        }
    });

    // 启动异步预取线程
    if (prefetch_enable) {
        prefetchThread = std::thread([this, file_list, level_max, max_bounding, backtrack_depth]() {
            while (true) {
                std::unique_lock<std::mutex> lock(prefetchMutex);
                prefetchCv.wait(lock, [this]() {
                    return prefetchQueue.size() < prefetchMaxSize || prefetchStop;
                });
                if (prefetchStop) break;
                if (prefetchNextFileIndex >= file_list->size()) break;

                // 获取下一个文件名
                std::string file = (*file_list)[prefetchNextFileIndex++];
                UInt file_index = prefetchNextFileIndex - 1;
                lock.unlock();

                // === 耗时构建 ===
                auto octree_file = std::make_unique<OctreeFile>(
                    file, file_index, level_max, max_bounding);
                octree_file->octree_serializer->constructTree();
                octree_file->octree_serializer->genParentSeq(backtrack_depth);
                calculateStartIndex(octree_file.get());

                // === 放回队列 ===
                lock.lock();
                prefetchQueue.push_back(std::move(octree_file));
                lock.unlock();
                prefetchCv.notify_all();
            }
        });
    }

    // 这一整段为了保存第一个八叉树
    auto first_file = std::make_unique<OctreeFile>(file_list->at(0), 0, level_max, max_bounding);
    first_file.get()->octree_serializer->constructTree();
    first_file.get()->octree_serializer->genParentSeq(backtrack_depth);
    auto &first_file_buf = *(first_file.get()->octree_serializer->contextTensor);
    UInt context_len = first_file_buf.dimension(0);
    Eigen::array<Eigen::Index, 3> offsets = {0, first_file_buf.dimension(1) - 1, 1};
    Eigen::array<Eigen::Index, 3> extents = {context_len, 1, 1};
    // 得到 (rows,1,1) 的张量
    Tensor3dRowMajor sliceTensor = first_file_buf.slice(offsets, extents).eval();
    // 直接用指针访问
    const UInt *src = sliceTensor.data();
    std::vector<uint8_t> values(context_len);
    // 批量转换：UInt → uint8_t，并减 1
    std::transform(src, src + context_len, values.begin(), [](UInt v) -> uint8_t {
        if (v == 0) v = 1;
        return static_cast<uint8_t>(v - 1);
    });
    // 保存二进制文件
    if (!training_mode) {
        asyncSaveFile(first_file.get()->file_index, first_file.get()->octree_serializer->rebuild_node_num,
                      first_file->octree_serializer->byte_num, std::move(values));
        // saveFile(first_file.get()->file_index, values);
    }
    first_file.get()->octree_next_context_index = context_len; //记录下一个开始的位置
    first_file.get()->wait_refer_index = context_len - 1; //记录需要去检索的参考序列
    first_file.get()->can_refer_level = level_max;
    first_file.get()->next_decoded_max_level = level_max + 1;
    octree_files.push_back(std::move(first_file));

    //后续八叉树可以只保留头
    for (next_ply_file_index = 1; next_ply_file_index < level_max + 2 && next_ply_file_index < file_list->size();
         next_ply_file_index++) {
        insertNextPlyFile(file_list->at(next_ply_file_index), next_ply_file_index);
    }
}

OctContext::~OctContext() { {
        std::lock_guard<std::mutex> lock(queueMutex);
        stop = true;
    }
    cv.notify_all();
    if (worker.joinable()) {
        worker.join();
    } {
        std::lock_guard<std::mutex> lock(prefetchMutex);
        prefetchStop = true;
    }
    prefetchCv.notify_all();

    if (prefetchThread.joinable()) {
        prefetchThread.join();
    }
}


Eigen::TensorMap<Tensor3dRowMajor> OctContext::getNextCurrentContext(OctreeFile *current_octree_file) {
    auto &current_buf = *(current_octree_file->octree_serializer->contextTensor);
    const UInt current_total_len = current_buf.dimension(0);

    if (current_octree_file->octree_next_context_index >= current_total_len) {
        current_octree_file->next_decoded_max_level = level_max + 1;
        // 返回空的 TensorMap（静态空tensor，保证指针合法）
        static Tensor3dRowMajor empty_tensor(0, 0, 0);
        auto empty_tensormap = Eigen::TensorMap<Tensor3dRowMajor>(empty_tensor.data(), 0, 0, 0);
        return empty_tensormap;
    }

    auto octree_next_context_index = current_octree_file->octree_next_context_index;
    auto current_coded_level = current_octree_file->next_decoded_max_level;
    auto current_coded_level_index = current_coded_level - 1;
    auto current_level_start = current_octree_file->octree_serializer->context_level_offset->at(
        current_coded_level_index);
    auto current_level_extent = current_octree_file->octree_serializer->context_level_extent->at(
        current_coded_level_index);
    auto current_level_end = current_level_start + current_level_extent;

    UInt len = std::min(spatial_context_len, current_level_end - octree_next_context_index);
    UInt start = octree_next_context_index;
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
    // auto current_view_ptr = std::make_unique<Eigen::Tensor<UInt, 3> >(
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
        current_octree_file->next_decoded_max_level = level_max + 1;
        current_octree_file->can_refer_level = level_max - 1;
    } else {
        current_octree_file->next_decoded_max_level = current_buf(current_octree_file->octree_next_context_index,
                                                                  current_buf.dimension(1) - 1, 2);
        current_octree_file->can_refer_level = current_octree_file->next_decoded_max_level - 2;
    }
    // return current_view_ptr;

    return current_map;
}

Eigen::TensorMap<Tensor3dRowMajor> OctContext::getNextReferContext(
    const OctreeFile *refer_octree_file, const UInt refer_index) {
    auto &refer_buf = *(refer_octree_file->octree_serializer->contextTensor);
    // 先初始化起点和长度，之后进行判断
    UInt refer_start = refer_index;
    UInt refer_extent = temporal_context_len;

    // 稍微偏移上下文位置，使得覆盖更广
    const UInt context_len_differ = (temporal_context_len - spatial_context_len) / 2; //求上下文位差，
    refer_start = refer_start > context_len_differ ? refer_start - context_len_differ : 0;

    //计算一下已经解码的长度
    // const auto tmp_next_decoded_max_level = refer_octree_file->next_decoded_max_level;
    // const auto refer_decoded_index = tmp_next_decoded_max_level > level_max
    //                                      ? tmp_next_decoded_max_level - 2
    //                                      : tmp_next_decoded_max_level - 3;
    const auto can_refer_level_index = refer_octree_file->can_refer_level - 1;
    const auto can_refer_len = refer_octree_file->octree_serializer->context_level_offset->at(can_refer_level_index)
                               + refer_octree_file->octree_serializer->context_level_extent->at(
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
    // 正常情况：返回一个新分配的 Tensor
    // Eigen::Tensor<UInt, 3> refer_view = refer_buf.slice(offsets, extents);
    //
    // return refer_view;
}

std::string OctContext::saveFile(UInt index, const UInt rebuild_node_num, const UInt byte_num,
                                 const std::vector<uint8_t> &values) {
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
    out_file += std::string(buf) + ".bg";

    std::ofstream ofs(out_file, std::ios::binary | std::ios::out);
    if (!ofs) {
        std::cerr << "Failed to open " << out_file << " for writing\n";
        return out_file;
    }

    // ===== 新增：写 64-bit header（两个 UInt32）=====
    uint32_t header[2];
    header[0] = static_cast<uint32_t>(rebuild_node_num);
    header[1] = static_cast<uint32_t>(byte_num);

    ofs.write(reinterpret_cast<const char *>(header), sizeof(header));

    /* ===== 新增：LZ4 压缩 ===== */
    const int src_size = static_cast<int>(values.size());
    const int max_dst_size = LZ4_compressBound(src_size);

    std::vector<char> compressed(max_dst_size);

    int compressed_size = LZ4_compress_default(
        reinterpret_cast<const char *>(values.data()),
        compressed.data(),
        src_size,
        max_dst_size
    );

    if (compressed_size <= 0) {
        throw std::runtime_error("LZ4 compression failed");
    }

    /* ===== 写压缩元信息 ===== */
    uint32_t original_size = src_size;
    uint32_t stored_size = compressed_size;

    ofs.write(reinterpret_cast<const char *>(&original_size), sizeof(uint32_t));
    ofs.write(reinterpret_cast<const char *>(&stored_size), sizeof(uint32_t));

    /* ===== 写压缩数据 ===== */
    ofs.write(compressed.data(), compressed_size);

    ofs.close();

    return out_file;
}

void OctContext::ensureDir(const std::string &path) {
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

void OctContext::asyncSaveFile(UInt file_index, UInt rebuild_node_num, UInt byte_num, std::vector<uint8_t> values) { {
        std::lock_guard<std::mutex> lock(queueMutex);
        taskQueue.emplace(file_index, rebuild_node_num, byte_num, std::move(values));
    }
    cv.notify_one();
}

std::tuple<std::vector<Eigen::TensorMap<Tensor3dRowMajor> >, std::vector<Eigen::TensorMap<Tensor3dRowMajor> >,
    std::vector<UInt> >
OctContext::getNextBatchInFrameParallelism() {
    std::vector<Eigen::TensorMap<Tensor3dRowMajor> > batch_context;
    std::vector<Eigen::TensorMap<Tensor3dRowMajor> > batch_refer_context;
    std::vector<UInt> batch_file_index;
    //通常情况下，队列第一个已经完成解码
    for (size_t i = 1; i < octree_files.size(); i++) {
        auto &current_octree_file = *(octree_files[i]);
        auto &refer_octree_file = *(octree_files[i - 1]);
        // 在此被访问到level越界的，说明最后一层编码完成
        if (current_octree_file.next_decoded_max_level > level_max) {
            current_octree_file.can_refer_level = level_max;
        }
        if (current_octree_file.next_decoded_max_level < refer_octree_file.next_decoded_max_level - 1 ||
            current_octree_file.next_decoded_max_level == level_max) {
            // 使用每一个层级作为分界点，层级间减 1方便作为阶梯，多文件逐级编码
            auto record_current_decoded_max_level = current_octree_file.next_decoded_max_level;
            // 这里记录一下，因为迭代多次需要找到已编码
            while (record_current_decoded_max_level == current_octree_file.next_decoded_max_level) {
                auto context_slice = getNextCurrentContext(&current_octree_file);
                UInt refer_index = calculateMostSimilarlyReferIndex(&current_octree_file, &refer_octree_file);
                auto refer_context_slice = getNextReferContext(&refer_octree_file, refer_index);
                if (context_slice.size() > 0) {
                    batch_context.push_back(context_slice);
                    batch_refer_context.push_back(refer_context_slice);
                    batch_file_index.push_back(current_octree_file.file_index);
                }
            }
        }
    }

    if (octree_files.size() > 1) {
        // 如果第二个已经完成解码，那第一个就不需要了
        if (octree_files[1]->next_decoded_max_level == level_max + 1) {
            popFrontPlyFile();
            if (next_ply_file_index < file_list->size()) {
                insertNextPlyFile(file_list->at(next_ply_file_index), next_ply_file_index);
                next_ply_file_index++;
            }
        }
    } else if (octree_files.size() > 0) {
        popFrontPlyFile();
    }

    return {batch_context, batch_refer_context, batch_file_index};
}

void OctContext::insertNextPlyFile(const std::string &file, UInt file_index) {
    std::unique_ptr<OctreeFile> octree_file;
    if (prefetch_enable) {
        std::unique_lock<std::mutex> lock(prefetchMutex);
        // 等待直到队列非空或预取线程结束
        prefetchCv.wait(lock, [this]() {
            return !prefetchQueue.empty() || prefetchStop;
        });

        if (!prefetchQueue.empty()) {
            octree_file = std::move(prefetchQueue.front());
            prefetchQueue.pop_front();
            lock.unlock();
            prefetchCv.notify_all(); // 允许预取线程填充新的
        } else {
            // 异常情况（队列空）
            lock.unlock();
            std::cerr << "[Warning] Prefetch queue empty, fallback to synchronous load.\n";
        }
    }

    if (!octree_file) {
        // 同步加载逻辑
        octree_file = std::make_unique<OctreeFile>(file, file_index, level_max, max_bounding);
        octree_file->octree_serializer->constructTree();
        octree_file->octree_serializer->genParentSeq(backtrack_depth);
        calculateStartIndex(octree_file.get());
    }

    auto &current_buf = *(octree_file->octree_serializer->contextTensor);
    UInt len = (octree_file->cause_start_index > 0) ? octree_file->cause_start_index : 0;
    Eigen::array<Eigen::Index, 3> offsets = {0, current_buf.dimension(1) - 1, 1};
    Eigen::array<Eigen::Index, 3> extents = {len, 1, 1};
    // 得到 (rows,1,1) 的张量
    Tensor3dRowMajor sliceTensor = current_buf.slice(offsets, extents).eval();
    // 直接用指针访问
    const UInt *src = sliceTensor.data();
    std::vector<uint8_t> values(len);
    // 批量转换：UInt → uint8_t，并减 1
    std::transform(src, src + len, values.begin(), [](UInt v) -> uint8_t {
        if (v == 0) v = 1;
        return static_cast<uint8_t>(v - 1);
    });
    // 保存二进制文件
    if (!training_mode) {
        asyncSaveFile(octree_file->file_index, octree_file->octree_serializer->rebuild_node_num,
                      octree_file->octree_serializer->byte_num, std::move(values));
        // saveFile(octree_file->file_index, values);
    }
    octree_file->octree_next_context_index = len; //记录下一个开始的位置
    octree_file->wait_refer_index = 0; //记录需要去检索的参考序列
    octree_file->next_decoded_max_level = current_buf(octree_file->octree_next_context_index,
                                                      current_buf.dimension(1) - 1, 2);

    octree_files.push_back(std::move(octree_file));
}

void OctContext::popFrontPlyFile() {
    if (!octree_files.empty()) {
        // 把即将弹出的对象移到缓存
        cached_files.push_back(std::move(octree_files.front()));
        octree_files.pop_front();

        // 如果缓存超过3个，才真正析构最老的
        if (cached_files.size() > 3) {
            cached_files.pop_front();
        }
    }
}

void OctContext::calculateStartIndex(OctreeFile *current_octree_file) const {
    if (current_octree_file == nullptr) {
        throw std::runtime_error("contextSeq is nullptr, please run genParentSeq() first.");
    }
    auto &buf = *(current_octree_file->octree_serializer->contextTensor);
    auto total_node_num = buf.dimension(0);
    UInt back_track_index = backtrack_depth - 1;
    UInt father_index = back_track_index - 1;

    for (ssize_t i = 0; i < total_node_num; i++) {
        if (buf(spatial_context_len + i, father_index, 0) < buf(i, back_track_index, 0)) {
            current_octree_file->cause_start_index = i;
            return;
        }
    }
    throw std::runtime_error("TICDContext::calculateStartIndex() failed");
}

UInt OctContext::calculateMostSimilarlyReferIndex(const OctreeFile *current_octree_file,
                                                  const OctreeFile *refer_octree_file) {
    auto &current_buf = *(current_octree_file->octree_serializer->contextTensor);
    UInt current_level = current_buf(current_octree_file->wait_refer_index, current_buf.dimension(1) - 1, 2);
    Eigen::array<Eigen::Index, 3> curr_offsets = {
        current_octree_file->wait_refer_index, current_buf.dimension(1) - 1, 4
    };
    Eigen::array<Eigen::Index, 3> curr_extents = {1, 1, 3};
    TensorFloat2DRowMajor curr_pos = current_buf.slice(curr_offsets, curr_extents).reshape(
        Eigen::array<Eigen::Index, 2>{1, 3}).cast<float>();


    auto &reference_buf = *(refer_octree_file->octree_serializer->contextTensor);
    vector<UInt> &reference_offset = *(refer_octree_file->octree_serializer->context_level_offset);
    vector<UInt> &reference_extent = *(refer_octree_file->octree_serializer->context_level_extent);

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
