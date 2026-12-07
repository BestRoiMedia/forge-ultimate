#include "forge/Video.hpp"
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#include <chrono>
#include <filesystem>
#include <thread>
namespace forge {
struct VideoRecorder::Impl {
    VideoSpec spec;
    std::string error;
    size_t frames{};
    bool done{}, success{};
    AVAssetWriter* writer;
    AVAssetWriterInput* input;
    AVAssetWriterInputPixelBufferAdaptor* adaptor;
};
VideoRecorder::VideoRecorder(VideoSpec specification) : impl(std::make_unique<Impl>()) {
    impl->spec = std::move(specification);
    auto& s = impl->spec;
    if (s.width <= 0 || s.height <= 0 || s.width % 2 || s.height % 2 || s.width > 8192 ||
        s.height > 8192 || s.fps < 1 || s.fps > 240) {
        impl->error = "invalid dimensions or frame rate";
        return;
    }
    if (std::filesystem::exists(s.path)) {
        impl->error = "video destination already exists";
        return;
    }
    if (auto p = std::filesystem::path(s.path).parent_path(); !p.empty())
        std::filesystem::create_directories(p);
    NSError* error = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:s.path.c_str()]];
    impl->writer =
        [[AVAssetWriter alloc] initWithURL:url
                                  fileType:s.prores ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4
                                     error:&error];
    if (!impl->writer) {
        impl->error = (error && error.localizedDescription.UTF8String)
                          ? error.localizedDescription.UTF8String
                          : "cannot create AVAssetWriter";
        return;
    }
    NSDictionary* settings = @{
        AVVideoCodecKey : s.prores ? AVVideoCodecTypeAppleProRes422HQ : AVVideoCodecTypeH264,
        AVVideoWidthKey : @(s.width),
        AVVideoHeightKey : @(s.height)
    };
    impl->input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                     outputSettings:settings];
    impl->input.expectsMediaDataInRealTime = NO;
    NSDictionary* attrs = @{
        (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
        (NSString*)kCVPixelBufferWidthKey : @(s.width),
        (NSString*)kCVPixelBufferHeightKey : @(s.height),
        (NSString*)kCVPixelBufferIOSurfacePropertiesKey : @{}
    };
    impl->adaptor = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:impl->input
                                   sourcePixelBufferAttributes:attrs];
    if (![impl->writer canAddInput:impl->input]) {
        impl->error = "video settings are not supported";
        return;
    }
    [impl->writer addInput:impl->input];
    impl->writer.shouldOptimizeForNetworkUse = YES;
    if (![impl->writer startWriting]) {
        impl->error = (impl->writer.error && impl->writer.error.localizedDescription.UTF8String)
                          ? impl->writer.error.localizedDescription.UTF8String
                          : "AVAssetWriter startWriting failed";
        return;
    }
    [impl->writer startSessionAtSourceTime:kCMTimeZero];
}
VideoRecorder::~VideoRecorder() {
    if (!impl->done && impl->writer)
        [impl->writer cancelWriting];
}
bool VideoRecorder::pushBGRA(const uint8_t* pixels, size_t bytesPerRow) {
    @autoreleasepool {
        if (!impl->error.empty() || impl->done)
            return false;
        if (!pixels || bytesPerRow < size_t(impl->spec.width) * 4) {
            impl->error = "invalid BGRA frame";
            return false;
        }
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!impl->input.readyForMoreMediaData) {
            if (impl->writer.status == AVAssetWriterStatusFailed ||
                std::chrono::steady_clock::now() > deadline) {
                impl->error = "video encoder did not accept frame";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CVPixelBufferRef buffer = nullptr;
        CVReturn result = CVPixelBufferPoolCreatePixelBuffer(
            kCFAllocatorDefault, impl->adaptor.pixelBufferPool, &buffer);
        if (result != kCVReturnSuccess) {
            impl->error = "cannot allocate video pixel buffer";
            return false;
        }
        CVPixelBufferLockBaseAddress(buffer, 0);
        auto* target = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(buffer));
        size_t stride = CVPixelBufferGetBytesPerRow(buffer);
        for (int y = 0; y < impl->spec.height; y++)
            memcpy(target + y * stride, pixels + y * bytesPerRow, size_t(impl->spec.width) * 4);
        CVPixelBufferUnlockBaseAddress(buffer, 0);
        BOOL ok =
            [impl->adaptor appendPixelBuffer:buffer
                        withPresentationTime:CMTimeMake(int64_t(impl->frames), impl->spec.fps)];
        CVPixelBufferRelease(buffer);
        if (!ok) {
            impl->error = (impl->writer.error && impl->writer.error.localizedDescription.UTF8String)
                              ? impl->writer.error.localizedDescription.UTF8String
                              : "AVAssetWriter appendPixelBuffer failed";
            return false;
        }
        ++impl->frames;
        return true;
    }
}
bool VideoRecorder::finish() {
    if (impl->done)
        return impl->success;
    impl->done = true;
    if (!impl->error.empty())
        return false;
    [impl->input markAsFinished];
    [impl->writer endSessionAtSourceTime:CMTimeMake(int64_t(impl->frames), impl->spec.fps)];
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [impl->writer finishWritingWithCompletionHandler:^{
      dispatch_semaphore_signal(semaphore);
    }];
    if (dispatch_semaphore_wait(semaphore, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC)) !=
        0) {
        [impl->writer cancelWriting];
        impl->error = "video finalization timeout";
        return false;
    }
    impl->success = impl->writer.status == AVAssetWriterStatusCompleted;
    if (!impl->success) {
        impl->error = (impl->writer.error && impl->writer.error.localizedDescription.UTF8String)
                          ? impl->writer.error.localizedDescription.UTF8String
                          : "AVAssetWriter finalization failed";
    }
    return impl->success;
}
size_t VideoRecorder::frames() const { return impl->frames; }
const std::string& VideoRecorder::error() const { return impl->error; }
} // namespace forge
