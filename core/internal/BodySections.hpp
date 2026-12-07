// Internal reference-hull helper for a part's measured extents in two orthogonal views.
#pragma once
#include "forge/ReferenceReview.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <string>

namespace forge::guided {
struct Station {
    double y;
    std::array<double,4> bounds;
};

struct Volume {
    std::string name;
    std::vector<Station> stations;
    double exponent{};
    double blend{};
    std::string plate;
    bool frontClip{};

    // Shape-preserving cubic interpolation on unequal station spacing. A local
    // extremum gets zero slope; measured widths cannot acquire spline overshoot.
    std::array<double,4> atHeight(double y) const {
        auto it = std::upper_bound(stations.begin(), stations.end(), y,
            [](double value,const Station& station){return value < station.y;});
        size_t hi = std::clamp<size_t>(size_t(it-stations.begin()),1,stations.size()-1), lo = hi-1;
        double span=stations[hi].y-stations[lo].y, t=std::clamp((y-stations[lo].y)/span,0.,1.);
        std::array<double,4> result{};
        for (size_t k=0;k<4;++k) {
            auto rate=[&](size_t i) {return (stations[i+1].bounds[k]-stations[i].bounds[k])/(stations[i+1].y-stations[i].y);};
            auto slope=[&](size_t i) {
                if (i==0) return rate(0);
                if (i+1==stations.size()) return rate(i-1);
                const double a=rate(i-1), b=rate(i);
                if (a*b<=0) return 0.;
                const double prev=stations[i].y-stations[i-1].y, next=stations[i+1].y-stations[i].y;
                const double w1=2*next+prev, w2=next+2*prev;
                return (w1+w2)/(w1/a+w2/b);
            };
            result[k]=(2*t*t*t-3*t*t+1)*stations[lo].bounds[k]+(t*t*t-2*t*t+t)*span*slope(lo)
                     +(-2*t*t*t+3*t*t)*stations[hi].bounds[k]+(t*t*t-t*t)*span*slope(hi);
        }
        return result;
    }
};
struct Volumes {
    const ReviewView *front{}, *profile{};
    std::vector<Volume> parts;
};
inline Volumes read(const nlohmann::json& spec,const std::vector<ReviewView>& views) {
    Volumes result;
    auto lookup=[&](const std::string& name)->const ReviewView* {
        for(const auto& view:views) if (view.camera.name==name) return &view;
        throw std::invalid_argument("body_sections references unknown view "+name);
    };
    result.front=lookup(spec.at("front_view").get<std::string>());
    result.profile=lookup(spec.at("profile_view").get<std::string>());
    const auto& f=result.front->camera; const auto& s=result.profile->camera;
    if (std::abs(f.towardCamera.x*s.towardCamera.x+f.towardCamera.z*s.towardCamera.z)>.05 || std::abs(f.up.y-1)>.005 || std::abs(s.up.y-1)>.005)
        throw std::invalid_argument("body_sections needs level, orthogonal front and profile views");
    for (const auto& item:spec.at("parts")) {
        Volume v;
        v.name=item.at("name").get<std::string>(); v.exponent=item.value("exponent",2.15);
        v.blend=item.value("blend_mm",12.)/1000; v.plate=item.value("plate",std::string());
        v.frontClip=item.value("clip_front_silhouette",false);
        if (!std::isfinite(v.exponent)||v.exponent<1.2||v.exponent>6.||!std::isfinite(v.blend)||v.blend<0||v.blend>.1)
            throw std::invalid_argument("body_sections exponent or blend out of range on "+v.name);
        for (const auto& r:item.at("rings")) {
            if (r.size()!=5) throw std::invalid_argument("body_sections ring needs y, front left/right, side front/back on "+v.name);
            double y=(f.originY+result.front->cropY-r[0].get<double>())/f.pixelsPerMeter;
            Station ring{y,{}};
            for (int k=0;k<4;++k) {
                auto& c=k<2?f:s; int offset=k<2?result.front->cropX:result.profile->cropX;
                ring.bounds[k]=(r[k+1].get<double>()-offset-c.originX)/c.pixelsPerMeter;
            }
            if (!std::isfinite(y)||!std::all_of(ring.bounds.begin(),ring.bounds.end(),[](double d){return std::isfinite(d);}) ||
                ring.bounds[1]<ring.bounds[0]||ring.bounds[3]<ring.bounds[2])
                throw std::invalid_argument("invalid body_sections extents on "+v.name);
            v.stations.push_back(ring);
        }
        std::sort(v.stations.begin(),v.stations.end(),[](const auto& a,const auto& b){return a.y<b.y;});
        if (v.stations.size()<2) throw std::invalid_argument("body_sections needs at least two rings on "+v.name);
        for(size_t i=1;i<v.stations.size();++i) if(v.stations[i].y-v.stations[i-1].y<1e-6)
            throw std::invalid_argument("duplicate body_sections ring height on "+v.name);
        result.parts.push_back(std::move(v));
    }
    if(result.parts.empty()) throw std::invalid_argument("body_sections needs one or more named parts");
    return result;
}

// At most one horizontal layer of distances is retained. Each station controls the
// extents of this part alone; a pouch or hand shall never set the torso's depth.
template<class Foreground>
void carve(const Volumes& vols,std::vector<uint8_t>& solid,std::vector<float>& occupancy,Vec3 low,int nx,int ny,int nz,double pitch,Foreground frontForeground) {
    const auto& front=vols.front->camera; const auto& side=vols.profile->camera;
    std::vector<float> distance(size_t(nx)*nz);
    occupancy.assign(solid.size(),0.f);
    for(int y=1;y+1<ny;++y) {
        double up=low.y+y*pitch;
        std::fill(distance.begin(),distance.end(),1e6f);
        for (const Volume& v:vols.parts) {
            auto& rings=v.stations;
            double cap=std::max(rings.front().y-up,up-rings.back().y);
            if (cap>v.blend+pitch) continue;
            auto b=v.atHeight(up);
            double cx=(b[1]+b[0])/2, cz=(b[3]+b[2])/2;
            double a=std::max((b[1]-b[0])/2,pitch*.3), r=std::max((b[3]-b[2])/2,pitch*.3);
            const double pad=v.blend+pitch;
            for(int z=1;z+1<nz;++z) for(int x=1;x+1<nx;++x) {
                double xx=low.x+x*pitch, zz=low.z+z*pitch;
                double u=std::abs(front.towardCamera.z*xx-front.towardCamera.x*zz-cx);
                double w=std::abs(side.towardCamera.z*xx-side.towardCamera.x*zz-cz);
                if(u>a+pad || w>r+pad) continue;
                if(v.frontClip&&!frontForeground(Vec3{xx,up,zz})) continue;
                double t=std::pow(std::pow(u/a,v.exponent)+std::pow(w/r,v.exponent),1/v.exponent);
                double d=std::max(cap,(t-1)*std::min(a,r));
                float& base=distance[size_t(z)*nx+x];
                if(v.blend>1e-6 && std::fabs(base-d)<v.blend) {
                    const double h=1-std::fabs(base-d)/v.blend;
                    base=float(std::min<double>(base,d)-v.blend*h*h*.25);
                } else base=std::min(base,float(d));
            }
        }
        for(int z=0;z<nz;++z) for(int x=0;x<nx;++x) {
            const size_t i=(size_t(y)*nz+z)*nx+x;
            const double d=distance[size_t(z)*nx+x];
            solid[i]=d<0;
            occupancy[i]=float(std::clamp(.5-d/(pitch*4.),0.,1.));
        }
    }
}
} // namespace forge::guided
