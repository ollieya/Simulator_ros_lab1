#include <gazebo/gazebo_client.hh>
#include <gazebo/transport/transport.hh>
#include <gazebo/msgs/msgs.hh>
#include <chrono>
#include <mutex>
#include <vector>
#include <iostream>
#include <thread>
struct Row {double wall; int cam; long long stamp;};
std::mutex mutex_; std::vector<Row> rows;
void save(ConstImageStampedPtr &m, int cam) {
  double wall=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  std::lock_guard<std::mutex> lock(mutex_);
  rows.push_back({wall,cam,1000000000LL*m->time().sec()+m->time().nsec()});
}
void front(ConstImageStampedPtr &m) {save(m,0);}
void line(ConstImageStampedPtr &m) {save(m,1);}
int main(int argc,char **argv) {
  gazebo::client::setup(argc,argv);
  gazebo::transport::NodePtr node(new gazebo::transport::Node()); node->Init();
  auto a=node->Subscribe("~/autorace/base_footprint/camera/image",front);
  auto b=node->Subscribe("~/autorace/base_footprint/camera_line/image",line);
  std::this_thread::sleep_for(std::chrono::seconds(atoi(argv[1])));
  a.reset(); b.reset(); gazebo::client::shutdown();
  std::cout<<"wall,camera,stamp_ns\n";
  for (auto r:rows) std::cout.precision(17),std::cout<<r.wall<<","<<r.cam<<","<<r.stamp<<"\n";
}
