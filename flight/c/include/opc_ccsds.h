/* CCSDS Space Packet Protocol (133.0-B) codec with CRC-16/CCITT-FALSE trailer. No dynamic memory. */
#ifndef OPC_CCSDS_H
#define OPC_CCSDS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPC_CCSDS_HDR_LEN 6u
#define OPC_CCSDS_CRC_LEN 2u
#define OPC_CCSDS_APID_MAX 2047u
#define OPC_CCSDS_MAX_PAYLOAD (65536u - OPC_CCSDS_CRC_LEN)

typedef enum {
    OPC_OK = 0,
    OPC_ERR_ARG = -1,
    OPC_ERR_SHORT = -2,
    OPC_ERR_LEN = -3,
    OPC_ERR_VER = -4,
    OPC_ERR_CRC = -5,
    OPC_ERR_APID = -6,
    OPC_ERR_SIZE = -7,
    OPC_ERR_FULL = -8
} opc_status_t;

typedef struct {
    uint16_t apid;
    uint16_t seq;
    uint8_t ptype;            /* 0 = telemetry, 1 = telecommand */
    const uint8_t *payload;   /* points into the caller's buffer */
    uint16_t payload_len;
} opc_packet_t;

uint16_t opc_crc16_ccitt(const uint8_t *data, size_t len, uint16_t init);

/* Returns total packet length (>0) or a negative opc_status_t. */
int opc_ccsds_pack(uint16_t apid, uint16_t seq, uint8_t ptype, const uint8_t *payload, size_t payload_len,
                   uint8_t *out, size_t out_cap);

/* Returns OPC_OK or a negative opc_status_t; validates version, length field and CRC. */
int opc_ccsds_unpack(const uint8_t *raw, size_t len, opc_packet_t *pkt);

#ifdef __cplusplus
}
#endif
#endif
