#pragma once
#import <Foundation/Foundation.h>
#include <nlohmann/json.hpp>

// Generate view-local image coordinates and rough, editable body-part proposals.
nlohmann::json importReferenceImages(NSArray<NSURL*>* images, NSURL* assetDirectory,
                                     NSString* documentTitle);
NSString* referenceImageURL(NSURL* image, int width, int height, bool requirePNG = false);
