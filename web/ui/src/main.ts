import { mount } from "svelte";
import "@kenn-io/kit-ui/theme.css";
import "@kenn-io/kit-ui/fonts.css";
import "./app.css";
import App from "./App.svelte";

export default mount(App, { target: document.getElementById("app")! });
