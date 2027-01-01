import hwDef
import board
import busio
import adafruit_ads1x15.ads1115 as ADS
from adafruit_ads1x15.analog_in import AnalogIn


def pack_percentage(voltage):
    return (voltage / 2 - hwDef.batCellEmpty) / (hwDef.batCellFull - hwDef.batCellEmpty) * 100


class packSensor:
    def __init__(self):
        self.i2c = busio.I2C(board.SCL, board.SDA)
        self.ads = ADS.ADS1115(self.i2c)
        self.batInput = AnalogIn(self.ads, hwDef.batInputPin)

    def getPackVoltage(self):
        return self.batInput.voltage * hwDef.batDivRatio

    def getPackSOC(self, pack_voltage=None):
        if pack_voltage is None:
            pack_voltage = self.getPackVoltage()
        self.cellAverageVoltage = pack_voltage / 2
        self.percentage = pack_percentage(pack_voltage)
        return self.percentage
