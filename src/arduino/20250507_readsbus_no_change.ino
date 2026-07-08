#include "sbus.h"

/* 定义SBUS接收和发送对象 */
bfs::SbusRx sbus_rx(&Serial1, 17, 16, true);  // 使用Serial1，RX=17, TX=16
bfs::SbusTx sbus_tx(&Serial1, 17, 16, true);  // 使用Serial1，RX=17, TX=16

void setup() {
  Serial.begin(115200);
  Serial.println("SBUS转发器启动...");

  sbus_rx.Begin();
  sbus_tx.Begin();
}

void loop() {
  // 检查是否有新的接收数据
  if (sbus_rx.Read()) {
    // 获取接收到的数据
    bfs::SbusData data = sbus_rx.data();

    // 打印 CH1 ~ CH10 的数据，补零到 4 位
    Serial.print("CH1:");
    Serial.printf("%04d", data.ch[0]);
    Serial.print("  CH2:");
    Serial.printf("%04d", data.ch[1]);
    Serial.print("  CH3:");
    Serial.printf("%04d", data.ch[2]);
    Serial.print("  CH4:");
    Serial.printf("%04d", data.ch[3]);
    Serial.print("  CH5:");
    Serial.printf("%04d", data.ch[4]);
    Serial.print("  CH6:");
    Serial.printf("%04d", data.ch[5]);
    Serial.print("  CH7:");
    Serial.printf("%04d", data.ch[6]);
    Serial.print("  CH8:");
    Serial.printf("%04d", data.ch[7]);
    Serial.print("  CH9:");
    Serial.printf("%04d", data.ch[8]);
    Serial.print("  CH10:");
    Serial.printf("%04d\n", data.ch[9]);

    // 发送出去
    sbus_tx.data(data);
    sbus_tx.Write();
  }
}
