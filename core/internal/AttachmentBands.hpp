// Review-driven belts and short retainers. Each band is sliced from the same
// body and carried objects that are about to be exported.
#pragma once
#include "forge/Core.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace forge::attachments {
struct P { double x,z; };
using Segment=std::array<P,2>;
inline P minus(P a,P b) { return {a.x-b.x,a.z-b.z}; }
inline double cross2(P a,P b) { return a.x*b.z-a.z*b.x; }
template<class Part>
std::vector<Segment> slice(const Part& part,double y) {
    std::vector<Segment> segments;
    for (size_t t=0;t<part.faces.size();t+=3) {
        P ends[2]; int n=0;
        for (int k=0;k<3;++k) {
            const auto a=part.points[part.faces[t+k]], b=part.points[part.faces[t+(k+1)%3]];
            if ((a.y>y)==(b.y>y)) continue;
            const double f=(y-a.y)/(b.y-a.y);
            ends[n++]={a.x+f*(b.x-a.x),a.z+f*(b.z-a.z)};
        }
        if (n==2) segments.push_back({ends[0],ends[1]});
    }
    return segments;
}
inline double nearest(const std::vector<Segment>& segments,P origin,P direction) {
    double hit=std::numeric_limits<double>::infinity();
    for (const auto& seg:segments) {
        const P d=minus(seg[1],seg[0]), a=minus(seg[0],origin);
        const double denom=cross2(direction,d);
        if (std::abs(denom)<1e-12) continue;
        const double t=cross2(a,d)/denom, u=cross2(a,direction)/denom;
        if (t>=0 && u>=-1e-8 && u<=1+1e-8) hit=std::min(hit,t);
    }
    return hit;
}
inline std::vector<P> convex(std::vector<P> pts) {
    std::sort(pts.begin(),pts.end(),[](P a,P b){return a.x==b.x?a.z<b.z:a.x<b.x;});
    std::vector<P> hull;
    for (int side=0;side<2;++side) {
        const size_t first=hull.size();
        for (const P p:pts) {
            while (hull.size()>=first+2 && cross2(minus(hull.back(),hull[hull.size()-2]),minus(p,hull.back()))<=1e-10)
                hull.pop_back();
            hull.push_back(p);
        }
        if (!hull.empty()) hull.pop_back();
        std::reverse(pts.begin(),pts.end());
    }
    return hull;
}
template<class Part,class Spec>
void add(std::vector<Part>& parts,const Spec& spec) {
    const auto lookup=[&](const std::string& name)->const Part& {
        const auto it=std::find_if(parts.begin(),parts.end(),[&](const Part& p){return p.name==name;});
        if (it==parts.end()) throw std::invalid_argument("attachment_bands: unknown part "+name);
        return *it;
    };
    const double y=spec.at("height_m"), width=spec.at("width_mm").template get<double>()*.001;
    const double thick=spec.at("thickness_mm").template get<double>()*.001;
    if (!std::isfinite(y) || !std::isfinite(width) || !std::isfinite(thick) || width<=0 || thick<=0 || thick>=width) throw std::invalid_argument("attachment_bands: invalid cross-section");
    const std::string kind=spec.value("kind",std::string("body_belt"));
    if (kind!="body_belt" && kind!="retainer")
        throw std::invalid_argument("attachment_bands: unknown kind "+kind);
    const bool retaining=kind=="retainer";
    const std::string name=spec.at("name").template get<std::string>();
    if (name.empty() || std::any_of(parts.begin(),parts.end(),[&](const Part& p){return p.name==name;}))
        throw std::invalid_argument("attachment_bands: nonempty unique mesh name required");
    const auto& carried=spec.at("carries");
    if (!carried.is_array() || carried.empty()) throw std::invalid_argument("attachment_bands: at least one carried mesh required");
    const auto& support=lookup(spec.at("support").template get<std::string>());
    std::vector<const Part*> loads;
    for (const auto& entry:carried) {
        const auto* part=&lookup(entry.template get<std::string>());
        if (part==&support || std::find(loads.begin(),loads.end(),part)!=loads.end())
            throw std::invalid_argument("attachment_bands: repeated or self-supported carried mesh");
        loads.push_back(part);
    }
    const auto limits=spec.value("support_limits_x_m",std::array<double,2>{-1e6,1e6});
    if (!std::isfinite(limits[0]) || !std::isfinite(limits[1]) || limits[0]>=0 || limits[1]<=0)
        throw std::invalid_argument("attachment_bands: support limits must straddle the section centre");
    std::array<double,2> sockets{};
    if (retaining) {
        sockets=spec.at("socket_x_m").template get<std::array<double,2>>();
        if (!std::isfinite(sockets[0]) || !std::isfinite(sockets[1]) || std::abs(sockets[1]-sockets[0])<1e-6)
            throw std::invalid_argument("attachment_bands: two distinct finite socket positions required");
    }
    Part output{name,{},{},true};
    const int count=160;
    // Rounded cut edges and a flat leather face, with three independently sampled elevations.
    constexpr std::array<double,8> yy={-.5,-.46,-.40,.40,.46,.5,.46,-.46};
    constexpr std::array<double,8> depth={-.55,-.14,0,0,-.14,-.55,-1,-1};
    for (size_t j=0;j<yy.size();++j) {
        const double sectionY=y+yy[j]*width;
        const auto body=slice(support,sectionY);
        std::vector<std::vector<Segment>> objects;
        if (body.empty()) throw std::invalid_argument("attachment_bands: support has no section at requested height");
        for (const Part *load:loads) {
            auto section=slice(*load,sectionY);
            if (section.empty()) throw std::invalid_argument("attachment_bands: no section through "+load->name+" at mount height");
            objects.push_back(std::move(section));
        }
        std::vector<P> anchors;
        P origin{0,0};
        if (!retaining) {
            for (int i=0;i<count;++i) {
                const double angle=2*3.141592653589793*i/count;
                const P dir{std::sin(angle),std::cos(angle)};
                const double rBody=nearest(body,origin,dir);
                if (!std::isfinite(rBody)) throw std::invalid_argument("attachment_bands: body belt centre outside complete section");
                double supportRadius=rBody;
                if (spec.contains("support_limits_x_m") && std::abs(dir.x)>1e-8) {
                    // A waist/chest section can merge with an arm in the same mesh.
                    // Keep only the primary carrier inside its reviewed lateral bounds.
                    supportRadius=std::min(supportRadius,(dir.x<0?limits[0]:limits[1])/dir.x);
                }
                double r=supportRadius+.002;
                for (const auto& object:objects) {
                    const double rLoad=nearest(object,origin,dir);
                    if (std::isfinite(rLoad)) r=std::max(r,rLoad+.0025);
                }
                anchors.push_back({dir.x*r,dir.z*r});
            }
        } else {
            for (const auto& object:objects) for (const auto& seg:object) anchors.push_back(seg[0]);
            if (anchors.empty()) throw std::invalid_argument("attachment_bands: empty retainer section");
            // Extend the short loop into the independently solved rear support at two
            // actual attachment points. The drawing supplies their span and facing.
            for (double x:sockets) {
                const double t=nearest(body,{x,-2},{0,1});
                if (!std::isfinite(t)) throw std::invalid_argument("attachment_bands: missing retainer socket");
                anchors.push_back({x,-2+t+.004});
            }
        }
        const auto hull=convex(anchors);
        if (hull.size()<3) throw std::invalid_argument("attachment_bands: degenerate attachment contour");
        double area2=0;
        for (size_t k=0;k<hull.size();++k) area2+=cross2(hull[k],hull[(k+1)%hull.size()]);
        if (!std::isfinite(area2) || std::abs(area2)<1e-10)
            throw std::invalid_argument("attachment_bands: degenerate attachment perimeter");
        std::vector<Segment> edge;
        for (size_t k=0;k<hull.size();++k) edge.push_back({hull[k],hull[(k+1)%hull.size()]});
        if (retaining) { for (P a:hull) origin.x+=a.x,origin.z+=a.z; origin.x/=hull.size();origin.z/=hull.size(); }
        for (int i=0;i<count;++i) {
            const double angle=2*3.141592653589793*i/count;
            const P dir{std::sin(angle),std::cos(angle)};
            double r=nearest(edge,origin,dir);
            if (!std::isfinite(r)) throw std::invalid_argument("attachment_bands: missing loop perimeter on "+output.name+" at "+std::to_string(i));
            r+=(retaining?.002:0)+depth[j]*thick;
            output.points.push_back({origin.x+dir.x*r,sectionY,origin.z+dir.z*r});
        }
    }
    for (size_t j=0;j<yy.size();++j) for (int i=0;i<count;++i) {
        const int i2=(i+1)%count;
        const size_t j2=(j+1)%yy.size();
        const auto a=uint32_t(j*count+i),b=uint32_t(j*count+i2),c=uint32_t(j2*count+i2),d=uint32_t(j2*count+i);
        output.faces.insert(output.faces.end(),{a,b,c,a,c,d});
    }
    parts.push_back(std::move(output));
}
}
