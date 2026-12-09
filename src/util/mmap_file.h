#pragma once

#include <cstddef>
#include <filesystem>

namespace xs {

// Read-only memory map of a whole file. Move-only.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const std::byte* data() const { return data_; }
    size_t size() const { return size_; }
    const std::filesystem::path& path() const { return path_; }

private:
    void release() noexcept;

    std::filesystem::path path_;
    const std::byte* data_ = nullptr;
    size_t size_ = 0;
};

// Maps the pages of [data, data + bytes) into the process now, reading in what the page cache does not hold, where
// they belong to a file's memory map: rows read later at random places then fault no page in (a host table's). Memory
// that is not mapped is left alone.
void populate(const void* data, size_t bytes);

}  // namespace xs
