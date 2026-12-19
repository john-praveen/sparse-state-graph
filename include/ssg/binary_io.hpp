// Tiny helpers for reading and writing plain numbers and arrays in binary files.
// Files are written in the machine's own byte order (fine for this project;
// the README lists this as a limitation).
#pragma once

#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ssg {

template <class T>
void write_pod(std::ostream& out, const T& value) {
    static_assert(std::is_trivially_copyable<T>::value, "only plain data can be written like this");
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <class T>
T read_pod(std::istream& in) {
    static_assert(std::is_trivially_copyable<T>::value, "only plain data can be read like this");
    T value;
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("unexpected end of file");
    return value;
}

template <class T>
void write_array(std::ostream& out, const std::vector<T>& values) {
    static_assert(std::is_trivially_copyable<T>::value, "only plain data can be written like this");
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(T)));
    }
}

// Reads exactly `count` values. The caller must already have checked that
// `count` is sensible, otherwise a corrupt file could make us allocate a lot.
template <class T>
std::vector<T> read_array(std::istream& in, std::size_t count) {
    static_assert(std::is_trivially_copyable<T>::value, "only plain data can be read like this");
    std::vector<T> values(count);
    if (count > 0) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(count * sizeof(T)));
        if (!in) throw std::runtime_error("unexpected end of file");
    }
    return values;
}

}  // namespace ssg
