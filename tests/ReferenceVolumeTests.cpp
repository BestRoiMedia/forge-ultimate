#include "forge/anatomy/AnatomyGPU.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace forge::anatomy;
static void check(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
int main(int argc,char** argv){try{
 std::filesystem::path out=argc>1?argv[1]:"/tmp/forge-reference-contract";std::filesystem::create_directories(out);
 auto v=std::make_shared<ReferenceVolume>();v->nx=19;v->ny=21;v->nz=23;v->lo={-.2,-.2,-.2};v->hi={.2,.3,.2};
 for(int y=0;y<v->ny;y++)for(int z=0;z<v->nz;z++)for(int x=0;x<v->nx;x++){
  Vec3d p={-.2+.4*x/(v->nx-1),-.2+.5*y/(v->ny-1),-.2+.4*z/(v->nz-1)};
  v->values.push_back(float(length3(p-Vec3d{.01,.05,-.02})-.095+.02*p.x+.03*p.y));
 }
 v->validateAndBound();
 for(Vec3d p:std::vector<Vec3d>{{.035,.045,-.02},{-.044,.12,.07},{.09,.08,-.06}}){
  double expected=length3(p-Vec3d{.01,.05,-.02})-.095+.02*p.x+.03*p.y;
  check(std::abs(v->sample(p).value-expected)<.012,"trilinear sampling exceeds analytic sphere error budget");
 }
 v->detailW=33;v->detailH=35;v->detailMap={2,-2,.5,.9};for(int y=0;y<v->detailH;y++)for(int x=0;x<v->detailW;x++)v->detail.push_back(float(.00008*std::sin(.7*x)*std::cos(.8*y)));
 v->validateAndBound();v->save((out/"roundtrip.frefvol").string());auto loaded=ReferenceVolume::load((out/"roundtrip.frefvol").string());
 check(loaded->values==v->values&&loaded->detail==v->detail&&loaded->detailMap==v->detailMap,"geometry/relief cache roundtrip changed data");
 bool rejected=false;{std::ofstream f(out/"bad.frefvol",std::ios::binary);f<<"FREFVOL2";}try{ReferenceVolume::load((out/"bad.frefvol").string());}catch(...){rejected=true;}check(rejected,"truncated field cache accepted");
 auto nonsensical=*v;nonsensical.values[20]=std::numeric_limits<float>::infinity();rejected=false;try{nonsensical.validateAndBound();}catch(...){rejected=true;}check(rejected,"nonfinite geometry accepted");
 v->worldFromGrid={{.03,.04,-.05},Quatd::fromAxisAngle({0,1,0},.37)};
 EvaluatedAnatomyScene scene;scene.referenceHead=v;std::vector<Vec3d> probes;
 for(int y=0;y<7;y++)for(int x=0;x<7;x++)probes.push_back(v->worldFromGrid.transformPoint({-.10+x*.032,.075+y*.023,-.07+x*.011}));
 auto parity=verifyCPUGPUFieldParity(scene,probes,false);check(parity.parityPass,"reference volume and relief CPU/Metal parity failed");
 EvaluatedAnatomyScene capped;AnalyticCapsuleSegment tube;tube.a={0,0,0};tube.b={0,1,0};tube.rA=tube.rB=.2;tube.flatEnds=true;capped.tissueSegments.push_back(tube);
 check(std::abs(capped.evalBodyField({0,1.1,0}).value-.1)<1e-8,"flat end still has a spherical cap");
 check(verifyCPUGPUFieldParity(capped,{{0,1.1,0},{.1,.5,.1},{.3,1.05,0}},false).parityPass,"flat-cap CPU/Metal parity failed");
 CompiledFanaRecipe recipe;recipe.pose.presetName="independent_hinge_test";recipe.pose.joints["elbow.L"].swingTwistRad.x=-3.141592653589793/2;
 auto body=instantiateAnatomyScene(recipe);auto forearm=body.worldFrames.at("frame.L.wrist").translation-body.worldFrames.at("frame.L.elbow").translation;
 check(forearm.z<-.20&&std::abs(forearm.x)<.001,"elbow flexion rotates around the long axis instead of bending");
 std::cout<<parity.toJSON().dump(2)<<"\nReference geometry, relief, binary cache, flat ends and elbow-axis contracts passed\n";
 }catch(std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
