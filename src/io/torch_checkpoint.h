#pragma once

// A PyTorch checkpoint as torch.save writes it (a zip archive: data.pkl, the pickled object, and data/<key>, one
// file of raw values a storage), holding a state dict: tensors by name, memory-mapped, never copied. Read without
// Python: the archive's central directory, and the pickle run by a small machine that knows only what a state dict
// takes (dicts, lists, tuples, numbers, strings, torch's tensor rebuild functions over persistent storages), so a
// checkpoint that pickles anything else (arbitrary classes, code) is refused by name rather than run.

#include <filesystem>
#include <map>
#include <string>

#include "tensor/tensor.h"
#include "util/mmap_file.h"

namespace xs {

class TorchCheckpoint {
public:
    // `key`: when the pickled object is a dict holding a state dict under that key (a training checkpoint's
    // "generator", "state_dict", ...), that one; the object itself when it holds tensors. Tensors must be contiguous
    // and little-endian, of float32, float16, bfloat16, int64, int32, int8, uint8 or bool.
    explicit TorchCheckpoint(const std::filesystem::path& path, const std::string& key = "");

    const std::map<std::string, TensorView>& tensors() const { return tensors_; }
    const std::filesystem::path& path() const { return file_.path(); }

private:
    MappedFile file_;
    std::map<std::string, TensorView> tensors_;
};

}  // namespace xs
