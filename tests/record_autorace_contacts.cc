// Passive Gazebo Classic transport subscriber. Build with pkg-config gazebo.
#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>
#include <gazebo/gazebo_client.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/transport/transport.hh>

namespace {
volatile std::sig_atomic_t running = 1;

void stop(int) { running = 0; }

void contacts(ConstContactsPtr &message) {
  for (const auto &contact : message->contact()) {
    if (contact.collision1().find("autorace::") != 0 &&
        contact.collision2().find("autorace::") != 0) {
      continue;
    }
    const auto wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto sim = contact.time().sec() + contact.time().nsec() * 1e-9;
    std::cout.precision(15);
    std::cout << wall << '\t' << sim << '\t' << contact.collision1() << '\t'
              << contact.collision2() << '\t' << contact.position_size();
    for (int i = 0; i < contact.position_size(); ++i) {
      const auto &p = contact.position(i);
      std::cout << '\t' << p.x() << ',' << p.y() << ',' << p.z();
    }
    std::cout << '\n';
  }
}
}  // namespace

int main(int argc, char **argv) {
  gazebo::client::setup(argc, argv);
  gazebo::transport::NodePtr node(new gazebo::transport::Node());
  node->Init("default");
  auto subscription = node->Subscribe("~/physics/contacts", contacts);
  std::signal(SIGINT, stop);
  std::signal(SIGTERM, stop);
  while (running) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    std::cout.flush();
  }
  subscription.reset();
  node->Fini();
  gazebo::client::shutdown();
}
