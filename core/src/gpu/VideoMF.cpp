// Video recording on Windows: H.264 MP4 through Media Foundation's sink writer (the encoder that ships with Windows;
// nothing to install). Same interface as Video.mm (AVFoundation) on macOS. ProRes is not available here: a request
// for it writes H.264 at a high bit rate instead.
#include "forge/Video.hpp"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <cstring>
#include <filesystem>
#include <string>

namespace forge {
namespace {
template <class T>
void release(T*& p) {
    if (p) p->Release(), p = nullptr;
}
std::string hr(const char* what, HRESULT h) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), " (0x%08lx)", static_cast<unsigned long>(h));
    return std::string(what) + buf;
}
} // namespace

struct VideoRecorder::Impl {
    VideoSpec spec;
    IMFSinkWriter* writer{};
    DWORD stream{};
    size_t frames{};
    bool comInit{}, mfInit{}, finished{};
    std::string error;
    LONGLONG frameDuration{}; // 100 ns units
};

VideoRecorder::VideoRecorder(VideoSpec specification) : impl(std::make_unique<Impl>()) {
    Impl& m = *impl;
    m.spec = std::move(specification);
    if (m.spec.width <= 0 || m.spec.height <= 0 || (m.spec.width % 2) || (m.spec.height % 2)) {
        m.error = "video size must be positive and even";
        return;
    }
    const int fps = std::max(1, m.spec.fps);
    m.frameDuration = 10'000'000LL / fps;
    HRESULT h = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    m.comInit = SUCCEEDED(h);
    if (FAILED(h = MFStartup(MF_VERSION))) {
        m.error = hr("Media Foundation is unavailable", h);
        return;
    }
    m.mfInit = true;
    std::error_code ec;
    if (const auto parent = std::filesystem::path(m.spec.path).parent_path(); !parent.empty()) std::filesystem::create_directories(parent, ec);
    IMFAttributes* attrs = nullptr;
    MFCreateAttributes(&attrs, 2);
    attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);
    attrs->SetUINT32(MF_SINK_WRITER_DISABLE_THROTTLING, TRUE);
    const std::wstring wpath = std::filesystem::path(m.spec.path).wstring();
    h = MFCreateSinkWriterFromURL(wpath.c_str(), nullptr, attrs, &m.writer);
    release(attrs);
    if (FAILED(h)) {
        m.error = hr("cannot create the MP4 writer", h);
        return;
    }
    const UINT32 w = UINT32(m.spec.width), ht = UINT32(m.spec.height);
    const UINT32 bitrate = UINT32(std::min<double>(80e6, double(w) * ht * fps * (m.spec.prores ? 0.6 : 0.15)));
    IMFMediaType* outType = nullptr;
    MFCreateMediaType(&outType);
    outType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    outType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    outType->SetUINT32(MF_MT_AVG_BITRATE, bitrate);
    outType->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(outType, MF_MT_FRAME_SIZE, w, ht);
    MFSetAttributeRatio(outType, MF_MT_FRAME_RATE, UINT32(fps), 1);
    MFSetAttributeRatio(outType, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    h = m.writer->AddStream(outType, &m.stream);
    release(outType);
    if (FAILED(h)) {
        m.error = hr("H.264 encoder unavailable", h);
        release(m.writer);
        return;
    }
    IMFMediaType* inType = nullptr;
    MFCreateMediaType(&inType);
    inType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    inType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32); // BGRA in memory
    inType->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    inType->SetUINT32(MF_MT_DEFAULT_STRIDE, UINT32(w * 4)); // positive stride: top row first
    MFSetAttributeSize(inType, MF_MT_FRAME_SIZE, w, ht);
    MFSetAttributeRatio(inType, MF_MT_FRAME_RATE, UINT32(fps), 1);
    MFSetAttributeRatio(inType, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    h = m.writer->SetInputMediaType(m.stream, inType, nullptr);
    release(inType);
    if (FAILED(h) || FAILED(h = m.writer->BeginWriting())) {
        m.error = hr("cannot start the MP4 writer", h);
        release(m.writer);
    }
}

VideoRecorder::~VideoRecorder() {
    if (impl->writer && !impl->finished) finish();
    release(impl->writer);
    if (impl->mfInit) MFShutdown();
    if (impl->comInit) CoUninitialize();
}

bool VideoRecorder::pushBGRA(const uint8_t* pixels, size_t bytesPerRow) {
    Impl& m = *impl;
    if (!m.writer || m.finished) return false;
    const size_t row = size_t(m.spec.width) * 4, total = row * size_t(m.spec.height);
    IMFMediaBuffer* buf = nullptr;
    if (FAILED(MFCreateMemoryBuffer(DWORD(total), &buf))) return m.error = "out of memory for a video frame", false;
    BYTE* dst = nullptr;
    if (FAILED(buf->Lock(&dst, nullptr, nullptr)) || !dst) {
        release(buf);
        return m.error = "cannot lock Media Foundation video buffer", false;
    }
    for (int y = 0; y < m.spec.height; ++y) std::memcpy(dst + size_t(y) * row, pixels + size_t(y) * bytesPerRow, row);
    buf->Unlock();
    buf->SetCurrentLength(DWORD(total));
    IMFSample* sample = nullptr;
    if (FAILED(MFCreateSample(&sample)) || !sample) {
        release(buf);
        return m.error = "cannot allocate Media Foundation sample", false;
    }
    sample->AddBuffer(buf);
    sample->SetSampleTime(LONGLONG(m.frames) * m.frameDuration);
    sample->SetSampleDuration(m.frameDuration);
    const HRESULT h = m.writer->WriteSample(m.stream, sample);
    release(sample);
    release(buf);
    if (FAILED(h)) return m.error = hr("video frame rejected by the encoder", h), false;
    ++m.frames;
    return true;
}

bool VideoRecorder::finish() {
    Impl& m = *impl;
    if (!m.writer) return false;
    if (m.finished) return true;
    m.finished = true;
    const HRESULT h = m.writer->Finalize();
    if (FAILED(h)) return m.error = hr("cannot finish the MP4", h), false;
    return m.frames > 0;
}

size_t VideoRecorder::frames() const { return impl->frames; }
const std::string& VideoRecorder::error() const { return impl->error; }

} // namespace forge
