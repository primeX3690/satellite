BUILD ?= build
all: $(BUILD)/prime/mesh/Mesh.class
$(BUILD)/prime/mesh/Mesh.class: src/prime/mesh/Mesh.java
	mkdir -p $(BUILD) && javac -Xlint:all -Werror -d $(BUILD) src/prime/mesh/Mesh.java
clean:
	rm -rf $(BUILD)
.PHONY: all clean
