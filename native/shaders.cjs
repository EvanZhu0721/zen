const fs = require("node:fs");
const path = require("node:path");
const glslang = require(process.argv[2])();

function emit(stem, key, values = [""]) {
    const src = fs.readFileSync(path.join(__dirname, stem + ".comp"), "utf8");
    for (const value of values) {
        const code = key ? src.replaceAll(key, value + "u") : src;
        const words = glslang.compileGLSL(code, "compute");
        console.log("static const unsigned " + stem + value + "[] = {" + words.join(",") + "};");
    }
}

emit("many", "STRIDE", [8, 256]);
emit("stream_down");
emit("part", "SIDE", [0, 1]);
emit("pi_store");
emit("compose");
