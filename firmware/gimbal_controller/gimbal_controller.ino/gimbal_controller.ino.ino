#include <Servo.h>

Servo pitchAxis; // D9  - жёлтый (PWM3 / Pitch)
Servo yawAxis;   // D10 - голубой (PWM4 / Yaw)

const int MIN_US = 1000;
const int MAX_US = 2000;
const int CENTER_US = 1500;

void setup() {
  Serial.begin(115200);
  pitchAxis.attach(9);
  yawAxis.attach(10);
  pitchAxis.writeMicroseconds(CENTER_US);
  yawAxis.writeMicroseconds(CENTER_US);
  Serial.println("READY");
}

void loop() {
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();

    int commaIdx = line.indexOf(',');
    if (commaIdx > 0) {
      int pitchUs = constrain(line.substring(0, commaIdx).toInt(), MIN_US, MAX_US);
      int yawUs   = constrain(line.substring(commaIdx + 1).toInt(), MIN_US, MAX_US);

      pitchAxis.writeMicroseconds(pitchUs);
      yawAxis.writeMicroseconds(yawUs);

      Serial.print("OK ");
      Serial.print(pitchUs);
      Serial.print(",");
      Serial.println(yawUs);
    }
  }
}