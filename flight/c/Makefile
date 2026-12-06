CC      ?= gcc
CSTD    := -std=c11
WARN    := -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes -Wmissing-prototypes -Werror
INC     := -Iinclude
SRC     := src/opc_ccsds.c src/opc_bus.c src/opc_budget.c src/opc_fdir.c src/opc_exec.c src/opc_api.c
BUILD   ?= build

all: $(BUILD)/libopc.so $(BUILD)/test_opc $(BUILD)/opc_replay

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libopc.so: $(SRC) | $(BUILD)
	$(CC) $(CSTD) -O2 -fPIC -shared $(WARN) $(INC) $(SRC) -o $@

$(BUILD)/test_opc: $(SRC) tests/test_main.c | $(BUILD)
	$(CC) $(CSTD) -O2 $(WARN) $(INC) $(SRC) tests/test_main.c -o $@

$(BUILD)/opc_replay: $(SRC) tools/opc_replay.c | $(BUILD)
	$(CC) $(CSTD) -O2 -Wall -Wextra -Wpedantic -Werror $(INC) $(SRC) tools/opc_replay.c -o $@

test: $(BUILD)/test_opc
	$(BUILD)/test_opc

sanitize: | $(BUILD)
	$(CC) $(CSTD) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all $(WARN) $(INC) $(SRC) tests/test_main.c -o $(BUILD)/test_opc_asan
	$(BUILD)/test_opc_asan

valgrind: $(BUILD)/test_opc
	valgrind --error-exitcode=1 --leak-check=full -q $(BUILD)/test_opc

cppcheck:
	cppcheck --enable=warning,style,performance,portability --error-exitcode=1 --inline-suppr -q $(INC) src tests tools

clean:
	rm -rf $(BUILD)

.PHONY: all test sanitize valgrind cppcheck clean
