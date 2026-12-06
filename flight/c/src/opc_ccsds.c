#include "opc_ccsds.h"

uint16_t opc_crc16_ccitt(const uint8_t *data, size_t len, uint16_t init)
{
    uint16_t crc = init;
    size_t i;
    unsigned bit;
    for (i = 0u; i < len; i++) {
        crc = (uint16_t)(crc ^ (uint16_t)((uint16_t)data[i] << 8));
        for (bit = 0u; bit < 8u; bit++) {
            if ((crc & 0x8000u) != 0u) {
                crc = (uint16_t)((uint16_t)(crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

int opc_ccsds_pack(uint16_t apid, uint16_t seq, uint8_t ptype, const uint8_t *payload, size_t payload_len,
                   uint8_t *out, size_t out_cap)
{
    size_t total;
    size_t i;
    uint16_t w1, w2, len_field, crc;

    if (out == NULL || (payload == NULL && payload_len > 0u)) {
        return OPC_ERR_ARG;
    }
    if (apid > OPC_CCSDS_APID_MAX) {
        return OPC_ERR_APID;
    }
    if (payload_len > OPC_CCSDS_MAX_PAYLOAD || payload_len == 0u) {
        return OPC_ERR_SIZE;
    }
    total = OPC_CCSDS_HDR_LEN + payload_len + OPC_CCSDS_CRC_LEN;
    if (out_cap < total) {
        return OPC_ERR_FULL;
    }
    w1 = (uint16_t)(((uint32_t)(ptype & 1u) << 12) | ((uint32_t)apid & 0x7FFu));
    w2 = (uint16_t)(0xC000u | ((uint32_t)seq & 0x3FFFu)); /* unsegmented */
    len_field = (uint16_t)(payload_len + OPC_CCSDS_CRC_LEN - 1u);
    out[0] = (uint8_t)(w1 >> 8);
    out[1] = (uint8_t)(w1 & 0xFFu);
    out[2] = (uint8_t)(w2 >> 8);
    out[3] = (uint8_t)(w2 & 0xFFu);
    out[4] = (uint8_t)(len_field >> 8);
    out[5] = (uint8_t)(len_field & 0xFFu);
    for (i = 0u; i < payload_len; i++) {
        out[OPC_CCSDS_HDR_LEN + i] = payload[i];
    }
    crc = opc_crc16_ccitt(out, OPC_CCSDS_HDR_LEN + payload_len, 0xFFFFu);
    out[total - 2u] = (uint8_t)(crc >> 8);
    out[total - 1u] = (uint8_t)(crc & 0xFFu);
    return (int)total;
}

int opc_ccsds_unpack(const uint8_t *raw, size_t len, opc_packet_t *pkt)
{
    uint16_t w1, w2, ln, crc_rx, crc_calc;
    size_t payload_len;

    if (raw == NULL || pkt == NULL) {
        return OPC_ERR_ARG;
    }
    if (len < OPC_CCSDS_HDR_LEN + 1u + OPC_CCSDS_CRC_LEN) {
        return OPC_ERR_SHORT;
    }
    w1 = (uint16_t)(((uint16_t)raw[0] << 8) | raw[1]);
    w2 = (uint16_t)(((uint16_t)raw[2] << 8) | raw[3]);
    ln = (uint16_t)(((uint16_t)raw[4] << 8) | raw[5]);
    if ((size_t)ln + 1u + OPC_CCSDS_HDR_LEN != len) {
        return OPC_ERR_LEN;
    }
    if ((w1 >> 13) != 0u) {
        return OPC_ERR_VER;
    }
    crc_rx = (uint16_t)(((uint16_t)raw[len - 2u] << 8) | raw[len - 1u]);
    crc_calc = opc_crc16_ccitt(raw, len - OPC_CCSDS_CRC_LEN, 0xFFFFu);
    if (crc_rx != crc_calc) {
        return OPC_ERR_CRC;
    }
    payload_len = len - OPC_CCSDS_HDR_LEN - OPC_CCSDS_CRC_LEN;
    pkt->apid = (uint16_t)(w1 & 0x7FFu);
    pkt->seq = (uint16_t)(w2 & 0x3FFFu);
    pkt->ptype = (uint8_t)((w1 >> 12) & 1u);
    pkt->payload = &raw[OPC_CCSDS_HDR_LEN];
    pkt->payload_len = (uint16_t)payload_len;
    return OPC_OK;
}
