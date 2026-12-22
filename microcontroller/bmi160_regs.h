#pragma once

// ============================================================
//  Регистры и константы BMI160 (только то, что нужно классу Bmi160).
//  Значения собраны по даташиту; перед использованием сверьте
//  биты ACC_CONF, GYR_CONF и FIFO_CONFIG_1 с вашей ревизией.
// ============================================================

#define BMI160_BIT(n)                 (1u << (n))

// --- SPI ---
#define BMI160_SPI_MODE               SPI_MODE0
#define BMI160_SPI_READ_BIT           BMI160_BIT(7)   // старший бит адреса: 1 = чтение
#define BMI160_SPI_ADDR_MASK          0x7F

// --- Адреса регистров ---
#define BMI160_REG_CHIP_ID            0x00
#define BMI160_REG_DATA_GYR           0x0C   // GX, GY, GZ: 6 байт
#define BMI160_REG_DATA_ACC           0x12   // AX, AY, AZ: 6 байт
#define BMI160_REG_SENSORTIME         0x18   // 3 байта
#define BMI160_REG_FIFO_LENGTH        0x22   // 2 байта, 11 бит
#define BMI160_REG_FIFO_DATA          0x24
#define BMI160_REG_ACC_CONF           0x40
#define BMI160_REG_ACC_RANGE          0x41
#define BMI160_REG_GYR_CONF           0x42
#define BMI160_REG_GYR_RANGE          0x43
#define BMI160_REG_FIFO_CONFIG_1      0x47
#define BMI160_REG_CMD                0x7E
#define BMI160_REG_SPI_DUMMY          0x7F   // фиктивное чтение переключает чип в SPI

// --- CHIP_ID ---
#define BMI160_CHIP_ID_VALUE          0xD1

// --- Команды в регистр CMD ---
#define BMI160_CMD_ACC_NORMAL         0x11
#define BMI160_CMD_GYR_NORMAL         0x15
#define BMI160_CMD_FIFO_FLUSH         0xB0
#define BMI160_CMD_SOFT_RESET         0xB6

// --- Диапазон акселерометра (ACC_RANGE) ---
#define BMI160_ACC_RANGE_2G           0x03
#define BMI160_ACC_RANGE_4G           0x05
#define BMI160_ACC_RANGE_8G           0x08
#define BMI160_ACC_RANGE_16G          0x0C

// --- Диапазон гироскопа (GYR_RANGE) ---
#define BMI160_GYR_RANGE_2000DPS      0x00
#define BMI160_GYR_RANGE_1000DPS      0x01
#define BMI160_GYR_RANGE_500DPS       0x02
#define BMI160_GYR_RANGE_250DPS       0x03
#define BMI160_GYR_RANGE_125DPS       0x04

// --- Частота выдачи ODR (биты [3:0] в ACC_CONF и GYR_CONF) ---
#define BMI160_ODR_25HZ               0x06
#define BMI160_ODR_50HZ               0x07
#define BMI160_ODR_100HZ              0x08
#define BMI160_ODR_200HZ              0x09
#define BMI160_ODR_400HZ              0x0A
#define BMI160_ODR_800HZ              0x0B
#define BMI160_ODR_1600HZ             0x0C
#define BMI160_ODR_3200HZ             0x0D   // только гироскоп

// --- Режим фильтра ---
#define BMI160_ACC_BWP_SHIFT          4      // биты [6:4] в ACC_CONF
#define BMI160_ACC_BWP_NORMAL         0x02
#define BMI160_GYR_BWP_SHIFT          4      // биты [5:4] в GYR_CONF
#define BMI160_GYR_BWP_OSR4           0x00
#define BMI160_GYR_BWP_OSR2           0x01
#define BMI160_GYR_BWP_NORMAL         0x02

// --- Биты FIFO_CONFIG_1 ---
#define BMI160_FIFO_GYR_EN            BMI160_BIT(7)
#define BMI160_FIFO_ACC_EN            BMI160_BIT(6)
#define BMI160_FIFO_HEADER_EN         BMI160_BIT(4)
#define BMI160_FIFO_TIME_EN           BMI160_BIT(1)

// --- Маски ---
#define BMI160_FIFO_LENGTH_MASK       0x07FF

// --- Чувствительность (LSB на единицу) ---
#define BMI160_ACC_LSB_PER_G_2G       16384.0f
#define BMI160_ACC_LSB_PER_G_4G       8192.0f
#define BMI160_ACC_LSB_PER_G_8G       4096.0f
#define BMI160_ACC_LSB_PER_G_16G      2048.0f

#define BMI160_GYR_LSB_PER_DPS_2000   16.4f
#define BMI160_GYR_LSB_PER_DPS_1000   32.8f
#define BMI160_GYR_LSB_PER_DPS_500    65.6f
#define BMI160_GYR_LSB_PER_DPS_250    131.2f
#define BMI160_GYR_LSB_PER_DPS_125    262.4f

// --- Паузы ---
#define BMI160_DELAY_SOFT_RESET_MS    100
#define BMI160_DELAY_ACC_START_MS     5
#define BMI160_DELAY_GYR_START_MS     80     // гироскопу нужно около 55 мс
#define BMI160_DELAY_FIFO_FLUSH_MS    1
#define BMI160_DELAY_AFTER_WRITE_US   5