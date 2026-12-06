#include "opc_bus.h"
#include "opc_ccsds.h"

void opc_bus_init(opc_bus_t *b)
{
    uint32_t i;
    if (b == NULL) {
        return;
    }
    b->head = b->tail = b->count = 0u;
    b->dropped = 0u;
    for (i = 0u; i < OPC_BUS_MAX_TOPICS; i++) {
        b->n_subs[i] = 0u;
        b->published[i] = 0u;
    }
}

int opc_bus_subscribe(opc_bus_t *b, uint16_t topic, opc_bus_cb_t cb, void *user)
{
    uint32_t n;
    if (b == NULL || cb == NULL || topic >= OPC_BUS_MAX_TOPICS) {
        return OPC_ERR_ARG;
    }
    n = b->n_subs[topic];
    if (n >= OPC_BUS_MAX_SUBS) {
        return OPC_ERR_FULL;
    }
    b->cb[topic][n] = cb;
    b->user[topic][n] = user;
    b->n_subs[topic] = n + 1u;
    return OPC_OK;
}

int opc_bus_publish(opc_bus_t *b, uint16_t topic, const uint8_t *data, size_t len)
{
    opc_msg_t *m;
    size_t i;
    if (b == NULL || topic >= OPC_BUS_MAX_TOPICS || len > OPC_BUS_MAX_PAYLOAD || (data == NULL && len > 0u)) {
        return OPC_ERR_ARG;
    }
    if (b->count >= OPC_BUS_QUEUE_LEN) {
        b->dropped++;
        return OPC_ERR_FULL;
    }
    m = &b->q[b->tail];
    m->topic = topic;
    m->len = (uint8_t)len;
    for (i = 0u; i < len; i++) {
        m->data[i] = data[i];
    }
    b->tail = (b->tail + 1u) % OPC_BUS_QUEUE_LEN;
    b->count++;
    b->published[topic]++;
    return OPC_OK;
}

uint32_t opc_bus_dispatch(opc_bus_t *b)
{
    uint32_t delivered = 0u;
    uint32_t i;
    opc_msg_t msg;
    if (b == NULL) {
        return 0u;
    }
    while (b->count > 0u) {
        msg = b->q[b->head];
        b->head = (b->head + 1u) % OPC_BUS_QUEUE_LEN;
        b->count--;
        for (i = 0u; i < b->n_subs[msg.topic]; i++) {
            b->cb[msg.topic][i](&msg, b->user[msg.topic][i]);
            delivered++;
        }
    }
    return delivered;
}
