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
emit("fjord_up");

const fjord = ["pack", "expand", "reduce", "publish"].map(name => {
    const src = fs.readFileSync(path.join(__dirname, "fjord_" + name + ".comp"), "utf8");
    const words = glslang.compileGLSL(src, "compute");
    return "static const U " + name + "[] = {" + words.join(",") + "};";
});
if (process.argv[4] === "swell") {
    const src = fs.readFileSync(path.join(__dirname, "swell/fetch.comp"), "utf8");
    const words = glslang.compileGLSL(src, "compute");
    fjord.push("\nstatic const U surf_fetch[] = {" + words.join(",") + "};");
}
fs.writeFileSync(process.argv[3], "#define FJORD_AUDIT 0\n" + fjord.join("\n") + "\n");
