// CPU triangle rasterizer for the Inter-X comparison videos. Coordinates in pixels.
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
struct V {
 float x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(float s)const{return {x*s,y*s,z*s};}
 float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V unit()const{return *this*(1.f/sqrtf(dot(*this)+1e-12f));}
};
extern "C" void shade(int W,int H,int count,int split, V* p,int vertices,int* f,unsigned char* img,int ns,float scale){
 // Accumulate area-weighted normals after orthographic camera rotation.
 vector<V> n(vertices);
 for (int i=0; i<3*count; i+=3) {
  int a=f[i], b=f[i+1], c=f[i+2];
  V u=p[b]-p[a], v=p[c]-p[a];
  V cross={u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};
  for (int k : {a,b,c}) n[k]=n[k]+cross;
 }
 for (V& x : n) x=x.unit();
 vector<float> depth(W*H,-1e5);
 vector<V> norm(W*H);
 vector<int> mat(W*H,-1);
 for(int k=0;k<count;k++){
  int i=f[k*3],j=f[k*3+1],l=f[k*3+2]; V a=p[i],b=p[j],c=p[l];
  V u=b-a,v=c-a;float det=u.x*v.y-u.y*v.x;
  if(abs(det)<1e-6) continue;
  int x0=max(0,(int)ceil(min({a.x,b.x,c.x}))),x1=min(W-1,(int)floor(max({a.x,b.x,c.x})));
  int y0=max(0,(int)ceil(min({a.y,b.y,c.y}))),y1=min(H-1,(int)floor(max({a.y,b.y,c.y})));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   float s=((x-a.x)*v.y-(y-a.y)*v.x)/det,t=(u.x*(y-a.y)-u.y*(x-a.x))/det;
   if(s<-.00001||t<-.00001||s+t>1.00001) continue;
   float z=a.z+s*u.z+t*v.z;int m=y*W+x;
   if(z>depth[m]){depth[m]=z;norm[m]=(n[i]*(1-s-t)+n[j]*s+n[l]*t).unit();mat[m]=k>=split;}
  }
 }
 const V base[2]={{.162,.51,.77},{.945,.56,.265}};
 const V key=V{-.43f,-.68f,.59f}.unit(),fill=V{.75f,-.26f,.58f}.unit(),half=(key+V{0,0,1}).unit();
 vector<float> offs(2*ns);
 for(int j=0;j<ns;j++){float theta=2.399963*j;float r=(.45f+powf((j+.5f)/ns,1.6f)*32)*scale;offs[j*2]=cosf(theta)*r;offs[j*2+1]=sinf(theta)*r;}

 for(int y=0;y<H;y++) for(int x=0;x<W;x++){
   int id=y*W+x; if(mat[id]<0) continue;
   V N=norm[id];if(N.z<0)N=N*(-1);
   unsigned int seed=id*2654435761u; seed^=seed>>16;seed*=2246822519u;
   float theta=seed*1.462918e-9f;float cs=cosf(theta),sn=sinf(theta),ao=0;
   for(int j=0;j<ns;j++){
    int dx=lrintf(offs[j*2]*cs+offs[j*2+1]*sn),dy=lrintf(offs[j*2+1]*cs-offs[j*2]*sn);
    if((unsigned)(x+dx)>=W||(unsigned)(y+dy)>=H)continue;
    float dz=depth[id+dx+dy*W]-depth[id];if(abs(dz)>scale*40)continue;
    V dir{(float)dx,(float)dy,dz};
    float r2=dir.dot(dir);ao+=max(0.f,(dir.dot(N)-.07f*scale)/sqrtf(r2+.01f)-.025f)/(1+r2/(scale*scale*400));
   }
   float occ=max(.30f,1.f-1.72f*ao/ns);
   float diff=(.57f+.43f*max(0.f,N.dot(key))+.17f*max(0.f,N.dot(fill))-.06f*N.y);
   float spec=.16f*powf(max(0.f,N.dot(half)),24)+.12f*powf(1-N.z,3)+.04f;
   V col=(base[mat[id]]*diff+V{.87f,.95f,1}*spec)*occ;
   img[id*3]=min(255.f,col.x*255);img[id*3+1]=min(255.f,col.y*255);img[id*3+2]=min(255.f,col.z*255);
 }
}
