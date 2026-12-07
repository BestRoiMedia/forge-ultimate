#include "forge/anatomy/ReferenceVolume.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
namespace forge::anatomy {
static double axis(Vec3d v,int a){return a==0?v.x:a==1?v.y:v.z;}
void ReferenceVolume::validateAndBound(){
 if(nx<2||ny<2||nz<2||nx>512||ny>512||nz>512||values.size()!=size_t(nx)*ny*nz)throw std::runtime_error("invalid reference volume dimensions");
 auto h=hi-lo;if(!std::isfinite(h.x+h.y+h.z)||h.x<=0||h.y<=0||h.z<=0)throw std::runtime_error("invalid volume bounds");
 Vec3d step={h.x/(nx-1),h.y/(ny-1),h.z/(nz-1)},g{};
 auto idx=[&](int x,int y,int z){return(size_t(y)*nz+z)*nx+x;};
 for(int y=0;y<ny;y++)for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){
  float v=values[idx(x,y,z)];if(!std::isfinite(v))throw std::runtime_error("nonfinite reference field");
  if(x+1<nx)g.x=std::max(g.x,std::abs(values[idx(x+1,y,z)]-double(v))/step.x);
  if(y+1<ny)g.y=std::max(g.y,std::abs(values[idx(x,y+1,z)]-double(v))/step.y);
  if(z+1<nz)g.z=std::max(g.z,std::abs(values[idx(x,y,z+1)]-double(v))/step.z);
 }
 // Each trilinear partial is a convex combination of cell-edge differences.
 // Outside extension adds Euclidean box distance, hence the extra unit bound.
 lipschitz=std::max(1.,length3(g)+1.001);
 if(!detail.empty()){
  if(detailW<2||detailH<2||detailW>4096||detailH>4096||detail.size()!=size_t(detailW)*detailH)throw std::runtime_error("invalid detail field dimensions");
  for(double c:detailMap)if(!std::isfinite(c))throw std::runtime_error("nonfinite relief chart mapping");
  double dx=0,dy=0,amplitude=0;for(int y=0;y<detailH;y++)for(int x=0;x<detailW;x++){
   float h=detail[y*detailW+x];if(!std::isfinite(h))throw std::runtime_error("nonfinite detail");amplitude=std::max(amplitude,std::abs(double(h)));
   if(x+1<detailW)dx=std::max(dx,std::abs(detail[y*detailW+x+1]-double(h))*(detailW-1)*std::abs(detailMap[0]));
   if(y+1<detailH)dy=std::max(dy,std::abs(detail[(y+1)*detailW+x]-double(h))*(detailH-1)*std::abs(detailMap[1]));
  }
  lipschitz+=std::hypot(dx,dy)+amplitude*200.; // bilinear gradient plus bounded C1 mask gradients
 }

}
void ReferenceVolume::recondition(){
 validateAndBound();auto input=values;std::vector<float> distance(input.size(),1e6f);
 double steps[3]={(hi.x-lo.x)/(nx-1),(hi.y-lo.y)/(ny-1),(hi.z-lo.z)/(nz-1)};
 int sizes[3]={nx,ny,nz};size_t strides[3]={1,size_t(nx)*nz,size_t(nx)};
 for(int y=0;y<ny;y++)for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){
  size_t i=(size_t(y)*nz+z)*nx+x;int pos[3]={x,y,z};
  for(int a=0;a<3;a++)for(int sign:{-1,1})if(pos[a]+sign>=0&&pos[a]+sign<sizes[a]){
   size_t j=size_t(ptrdiff_t(i)+sign*ptrdiff_t(strides[a]));
   if((input[i]<0)!=(input[j]<0))distance[i]=std::min(distance[i],float(steps[a]*std::abs(input[i])/(std::abs(input[i])+std::abs(input[j]))));
  }
 }
 // Six-neighbor distance propagation improves tracing without moving sign-changing seeds.
 // This is a bounded level set, not advertised as an exact Euclidean SDF.
 // Fast sweeping for the anisotropic-grid Eikonal equation. Unlike L1/chamfer
 // propagation, this does not introduce axis-aligned distance terraces.
 for(int cycle=0;cycle<2;cycle++)for(int octant=0;octant<8;octant++){
  for(int yi=0;yi<ny;yi++)for(int zi=0;zi<nz;zi++)for(int xi=0;xi<nx;xi++){
   int x=(octant&1)?nx-1-xi:xi,y=(octant&2)?ny-1-yi:yi,z=(octant&4)?nz-1-zi:zi;
   size_t i=(size_t(y)*nz+z)*nx+x;int pos[3]={x,y,z};
   std::array<std::pair<double,double>,3> neighbors;
   for(int a=0;a<3;a++){
    double near=1e6;if(pos[a]>0)near=std::min(near,double(distance[i-strides[a]]));if(pos[a]+1<sizes[a])near=std::min(near,double(distance[i+strides[a]]));neighbors[a]={near,steps[a]};
   }
   if(neighbors[0].first>neighbors[1].first)std::swap(neighbors[0],neighbors[1]);if(neighbors[1].first>neighbors[2].first)std::swap(neighbors[1],neighbors[2]);if(neighbors[0].first>neighbors[1].first)std::swap(neighbors[0],neighbors[1]);
   double A=0,B=0,C=-1,solution=1e6;
   for(int k=0;k<3;k++){
    auto [near,h]=neighbors[k];double inv=1/(h*h);A+=inv;B+=near*inv;C+=near*near*inv;
    solution=(B+std::sqrt(std::max(0.,B*B-A*C)))/A;
    if(k==2||solution<=neighbors[k+1].first)break;
   }
   distance[i]=std::min(distance[i],float(solution));
  }
 }
 for(size_t i=0;i<values.size();i++)values[i]=input[i]<0?-distance[i]:distance[i];
 // Smooth the sampled level set itself, not its shading normals. This removes
 // grid-scale profile terraces; it is a documented geometry approximation.
 for(int pass=0;pass<3;pass++)for(int a=0;a<3;a++){
  auto old=values;for(int y=0;y<ny;y++)for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){
   size_t i=(size_t(y)*nz+z)*nx+x;int pos[3]={x,y,z};
   size_t before=pos[a]>0?i-strides[a]:i,after=pos[a]+1<sizes[a]?i+strides[a]:i;
   values[i]=.20f*old[before]+.60f*old[i]+.20f*old[after];
  }
 }

 validateAndBound();
}
static double smoothMask(double a,double b,double x){x=std::clamp((x-a)/(b-a),0.,1.);return x*x*(3-2*x);}
static double relief(const ReferenceVolume& v,Vec3d p){
 if(v.detail.empty())return 0;
 double mask=(1-smoothMask(.055,.088,std::abs(p.x)))*smoothMask(.070,.11,p.y)*(1-smoothMask(.245,.290,p.y))*(1-smoothMask(-.035,.005,p.z));
 if(mask<=0)return 0;
 double u=std::clamp(v.detailMap[0]*p.x+v.detailMap[2],0.,1.)*(v.detailW-1),w=std::clamp(v.detailMap[1]*p.y+v.detailMap[3],0.,1.)*(v.detailH-1);
 int x=std::min(int(u),v.detailW-2),y=std::min(int(w),v.detailH-2);double fx=u-x,fy=w-y;
 return mask*((v.detail[y*v.detailW+x]*(1-fx)+v.detail[y*v.detailW+x+1]*fx)*(1-fy)+(v.detail[(y+1)*v.detailW+x]*(1-fx)+v.detail[(y+1)*v.detailW+x+1]*fx)*fy);
}
FieldSample ReferenceVolume::sample(Vec3d world) const {
 auto p=worldFromGrid.inverseTransformPoint(world);Vec3d q={std::clamp(p.x,lo.x,hi.x),std::clamp(p.y,lo.y,hi.y),std::clamp(p.z,lo.z,hi.z)};
 double n[3]={double(nx-1),double(ny-1),double(nz-1)},f[3];int base[3];
 for(int a=0;a<3;a++){double u=(axis(q,a)-axis(lo,a))/(axis(hi,a)-axis(lo,a))*n[a];base[a]=std::clamp(int(u),0,int(n[a])-1);f[a]=u-base[a];}
 FieldSample out;out.value=0;Vec3d grad{};
 for(int dy=0;dy<2;dy++)for(int dz=0;dz<2;dz++)for(int dx=0;dx<2;dx++){
  float v=values[(size_t(base[1]+dy)*nz+base[2]+dz)*nx+base[0]+dx];
  double wx=dx?f[0]:1-f[0],wy=dy?f[1]:1-f[1],wz=dz?f[2]:1-f[2];
  out.value+=v*wx*wy*wz;
  grad.x+=v*(dx?1:-1)*wy*wz*n[0]/(hi.x-lo.x);
  grad.y+=v*(dy?1:-1)*wx*wz*n[1]/(hi.y-lo.y);
  grad.z+=v*(dz?1:-1)*wx*wy*n[2]/(hi.z-lo.z);
 }
 auto outside=p-q;double distance=length3(outside);out.value+=distance;
 if(p.x!=q.x)grad.x=0;if(p.y!=q.y)grad.y=0;if(p.z!=q.z)grad.z=0;
 if(distance>1e-12)grad=grad+outside/distance;
 if(!detail.empty()){out.value-=relief(*this,p);double e=1e-5;grad.x-=(relief(*this,p+Vec3d{e,0,0})-relief(*this,p-Vec3d{e,0,0}))/(2*e);grad.y-=(relief(*this,p+Vec3d{0,e,0})-relief(*this,p-Vec3d{0,e,0}))/(2*e);grad.z-=(relief(*this,p+Vec3d{0,0,e})-relief(*this,p-Vec3d{0,0,e}))/(2*e);}
 out.gradient=worldFromGrid.transformDirection(grad);out.lipschitzBound=lipschitz;
 out.distKind=DistanceKind::RawLevelSet;out.regionCode=1;out.material=AnatomyMaterial::Skin;return out;
}
void ReferenceVolume::save(const std::string& file) const {
 std::ofstream f(file,std::ios::binary);f.write("FREFVOL2",8);int32_t dims[3]={nx,ny,nz};f.write((char*)dims,sizeof(dims));double bounds[6]={lo.x,lo.y,lo.z,hi.x,hi.y,hi.z};f.write((char*)bounds,sizeof(bounds));f.write((char*)values.data(),values.size()*sizeof(float));int32_t dims2[2]={detailW,detailH};f.write((char*)dims2,sizeof(dims2));f.write((char*)detailMap.data(),sizeof(double)*4);f.write((char*)detail.data(),detail.size()*4);if(!f)throw std::runtime_error("reference volume save failed");
}
std::shared_ptr<ReferenceVolume> ReferenceVolume::load(const std::string& file){
 auto v=std::make_shared<ReferenceVolume>();std::ifstream f(file,std::ios::binary);char magic[8];int32_t dims[3];double bounds[6];f.read(magic,8);f.read((char*)dims,sizeof(dims));f.read((char*)bounds,sizeof(bounds));
 if(!f||(std::string(magic,8)!="FREFVOL1"&&std::string(magic,8)!="FREFVOL2")||dims[0]<2||dims[1]<2||dims[2]<2||dims[0]>512||dims[1]>512||dims[2]>512)throw std::runtime_error("invalid reference volume header");
 v->nx=dims[0];v->ny=dims[1];v->nz=dims[2];v->lo={bounds[0],bounds[1],bounds[2]};v->hi={bounds[3],bounds[4],bounds[5]};v->values.resize(size_t(v->nx)*v->ny*v->nz);f.read((char*)v->values.data(),v->values.size()*4);if(!f)throw std::runtime_error("truncated reference volume");if(std::string(magic,8)=="FREFVOL2"){int32_t dims2[2];f.read((char*)dims2,sizeof(dims2));f.read((char*)v->detailMap.data(),sizeof(double)*4);if(!f||dims2[0]<0||dims2[1]<0||dims2[0]>4096||dims2[1]>4096||(dims2[0]==0)!=(dims2[1]==0))throw std::runtime_error("invalid detail header");v->detailW=dims2[0];v->detailH=dims2[1];v->detail.resize(size_t(v->detailW)*v->detailH);f.read((char*)v->detail.data(),v->detail.size()*4);if(!f)throw std::runtime_error("truncated detail chart");}v->validateAndBound();return v;
}
}
