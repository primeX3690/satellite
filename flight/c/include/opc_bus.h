/* Static-memory publish/subscribe software bus (cFS SB analogue). */
#ifndef OPC_BUS_H
#define OPC_BUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPC_BUS_QUEUE_LEN 32u
#define OPC_BUS_MAX_TOPICS 16u
#define OPC_BUS_MAX_SUBS 4u
#define OPC_BUS_MAX_PAYLOAD 32u

typedef struct {
    uint16_t topic;
    uint8_t len;
    uint8_t data[OPC_BUS_MAX_PAYLOAD];
} opc_msg_t;

typedef void (*opc_bus_cb_t)(const opc_msg_t *msg, void *user);

typedef struct {
    opc_msg_t q[OPC_BUS_QUEUE_LEN];
    uint32_t head, tail, count;
    opc_bus_cb_t cb[OPC_BUS_MAX_TOPICS][OPC_BUS_MAX_SUBS];
    void *user[OPC_BUS_MAX_TOPICS][OPC_BUS_MAX_SUBS];
    uint32_t n_subs[OPC_BUS_MAX_TOPICS];
    uint32_t published[OPC_BUS_MAX_TOPICS];
    uint32_t dropped;
} opc_bus_t;

void opc_bus_init(opc_bus_t *b);
int opc_bus_subscribe(opc_bus_t *b, uint16_t topic, opc_bus_cb_t cb, void *user);
int opc_bus_publish(opc_bus_t *b, uint16_t topic, const uint8_t *data, size_t len);
uint32_t opc_bus_dispatch(opc_bus_t *b);

#ifdef __cplusplus
}
#endif
#endif
