import { Component, Suspense, type ReactNode } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";

import { createTranslator, SEMANTIC_IDS, semanticAttributes } from "@/lib/i18n";
import { INTERNAL_V5, isPracticePath } from "@/lib/navigation";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { Icon, type IconName } from "@/components/ui/Icon";

import { BackendUnreachableBanner } from "./BackendUnreachableBanner";
import { JournalRecoveryNotice } from "./JournalRecoveryNotice";
import styles from "./AppShell.module.css";

type RouteItem = {
  href: string;
  label: string;
  disabled?: boolean;
  disabledReason?: string;
};

type NavGroup = {
  id: string;
  items: RouteItem[];
  label?: string;
};

type AppShellProps = {
  busy?: boolean;
  notice?: ReactNode;
  locale?: import("@/lib/state/sessionDraft").UiLocale;
  homeLabel?: string;
  reloadLabel?: string;
  appName: string;
  navGroups: NavGroup[];
  navAriaLabel: string;
  skipLabel?: string;
  shellBody: string;
};

type RouteRecoveryProps = {
  bodyLabel: string;
  children: ReactNode;
  homeLabel?: string;
  reloadLabel: string;
  titleLabel: string;
};

class RouteRecovery extends Component<RouteRecoveryProps, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <Card as="section" className={styles.routeError} role="alert" aria-labelledby="route-error-title" data-testid="shell.route_error">
        <h2 id="route-error-title" className={styles.routeErrorTitle}>{this.props.titleLabel}</h2>
        <p className={styles.routeErrorBody}>{this.props.bodyLabel}</p>
        <div className={styles.routeErrorActions}>
          <Button variant="primary" onClick={() => window.location.reload()}>{this.props.reloadLabel}</Button>
          {this.props.homeLabel ? <Link className={styles.routeErrorLink} to="/">{this.props.homeLabel}</Link> : null}
        </div>
      </Card>
    );
  }
}

const routeSemanticAttributes = (href: string): Record<string, string> => {
  switch (href) {
    case "/history":
      return semanticAttributes(SEMANTIC_IDS.home.openHistory);
    case "/library":
      return semanticAttributes(SEMANTIC_IDS.home.openLibrary);
    case "/guide":
      return semanticAttributes(SEMANTIC_IDS.home.openGuide);
    case "/settings":
      return semanticAttributes(SEMANTIC_IDS.home.openSettings);
    default:
      return {};
  }
};

const routeIcons: Record<string, IconName> = {
  "/": INTERNAL_V5 ? "microphone" : "target",
  "/history": "history",
  "/library": "guide",
  "/guide": "guide",
  "/settings": "settings",
  "/settings#your-data": "settings",
};

export const AppShell = ({
  busy,
  notice,
  locale = "en",
  homeLabel,
  reloadLabel,
  appName,
  navGroups,
  navAriaLabel,
  skipLabel = "Skip to content",
  shellBody,
}: AppShellProps) => {
  const location = useLocation();
  const translate = createTranslator(locale);
  const dataHash = !INTERNAL_V5 && ["#your-data", "#journal-diagnostics", "#journal-restore", "#journal-fresh"].includes(location.hash);
  const primaryGroups = navGroups.filter((group) => group.id !== "preferences" && group.id !== "context");
  const contextGroups = navGroups.filter((group) => group.id === "context");
  const footerGroups = navGroups.filter((group) => group.id === "preferences");
  const navigationState = (href: string) => {
    if (href === "/runtime-setup" && location.pathname === href) return location.state;
    if (href.startsWith("/settings")) {
      if (location.pathname === "/settings") return location.state;
      const source = location.state;
      if (location.pathname === "/runtime-setup" && source?.returnTo === "/settings") {
        return { from: source.settingsFrom, focusConnectionId: source.connectionId, fromSetup: href === "/settings" };
      }
      return { from: location.pathname.slice(1) || "home" };
    }
    if (href === "/" || href === "/guide") return { from: location.pathname };
  };
  const renderRouteLink = (route: RouteItem) => route.disabled ? (
    <span key={route.href} className={styles.navDisabledItem}>
      <a
        className={`${styles.navLink} ${styles.navLinkDisabled}`}
        href={route.href}
        tabIndex={0}
        aria-disabled="true"
        aria-describedby={route.disabledReason ? `nav-disabled-${route.href.slice(1)}` : undefined}
        onClick={(event) => event.preventDefault()}
      >
        {route.label}
      </a>
      {route.disabledReason ? (
        <small className={styles.navDisabledReason} id={`nav-disabled-${route.href.slice(1)}`}>
          {route.disabledReason}
        </small>
      ) : null}
    </span>
  ) : (
    <NavLink
      key={route.href}
      to={route.href}
      state={navigationState(route.href)}
      className={({ isActive }) => `${styles.navLink} ${isActive && (route.href !== "/settings" || !dataHash) && (route.href !== "/settings#your-data" || dataHash) ? styles.navLinkActive : ""} ${route.href === "/" && location.pathname !== "/" && isPracticePath(location.pathname) ? styles.navLinkSectionActive : ""}`}
      aria-current={route.href === "/settings" ? (dataHash ? false : "page") : route.href === "/settings#your-data" ? (dataHash ? "page" : false) : undefined}
      {...routeSemanticAttributes(route.href)}
    >
      {routeIcons[route.href] ? <Icon name={routeIcons[route.href]} size={20} /> : null}
      {route.label}
    </NavLink>
  );

  return (
    <div className={styles.shell}>
      <a
        className={styles.skipLink}
        href="#main-content"
        onClick={(event) => {
          event.preventDefault();
          document.getElementById("main-content")?.focus();
        }}
      >
        {skipLabel}
      </a>
      {INTERNAL_V5 && <header className={styles.top}>
        <h1><span><Icon name="microphone" size={21} /></span>{appName}</h1>
        {!busy && <>
          <nav aria-label={navAriaLabel}>
            {renderRouteLink({ href: "/", label: translate("nav.practice") })}
            {renderRouteLink({ href: "/library", label: translate("nav.topics") })}
            {renderRouteLink({ href: "/history", label: translate("nav.recordings") })}
          </nav>
          <div>
            <Link to="/settings#interface-language" state={navigationState("/settings")}
              className={styles.navLink} aria-label={translate("settings.ui_locale")}>
              <Icon name="language" size={20} />{locale.toUpperCase()}
            </Link>
            {renderRouteLink({ href: "/settings", label: translate("nav.settings") })}
          </div>
        </>}
      </header>}
      <div className={styles.container}>
        {!INTERNAL_V5 && <header className={styles.header}>
          <div className={styles.brandBlock}>
            <h1 className={styles.title}>{appName}</h1>
            <p className={styles.body}>{shellBody}</p>
          </div>
        </header>}

        {notice}
        <BackendUnreachableBanner locale={locale} />
        <JournalRecoveryNotice locale={locale} />
        <div className={INTERNAL_V5 ? undefined : styles.layout}>
          {!INTERNAL_V5 && <Card as="div" className={styles.sidebar}>
            <nav
              aria-label={navAriaLabel}
              className={styles.nav}
            >
              <div className={styles.navPrimary}>
                {primaryGroups.map((group) => (
                  <div
                    key={group.id}
                    className={styles.navGroup}
                    data-nav-group={group.id}
                  >
                    {group.label ? (
                      <span className={styles.navGroupLabel}>{group.label}</span>
                    ) : null}
                    <div className={styles.navLinks}>
                      {group.items.map(renderRouteLink)}
                    </div>
                  </div>
                ))}
              </div>
              {contextGroups.map((group) => (
                <div key={group.id} className={styles.navContext} data-nav-group={group.id} role="group" aria-labelledby={`nav-${group.id}-label`}>
                  {group.label ? <span className={styles.navGroupLabel} id={`nav-${group.id}-label`}>{group.label}</span> : null}
                  <div className={styles.navLinks}>{group.items.map(renderRouteLink)}</div>
                </div>
              ))}
              {footerGroups.length > 0 ? (
                <div className={styles.navFooter}>
                  {footerGroups.map((group) => (
                    <div key={group.id} className={styles.navGroup} data-nav-group={group.id} role="group" aria-labelledby={`nav-${group.id}-label`}>
                      {group.label ? <span className={styles.navGroupLabel} id={`nav-${group.id}-label`}>{group.label}</span> : null}
                      <div className={styles.navLinks}>{group.items.map(renderRouteLink)}</div>
                    </div>
                  ))}
                </div>
              ) : null}
            </nav>
          </Card>}

          <main className={styles.main} id="main-content" tabIndex={-1}>
            <RouteRecovery
              key={location.pathname}
              titleLabel={translate("shell.route_error_title")}
              bodyLabel={translate("shell.route_error_body")}
              reloadLabel={reloadLabel ?? translate("nav.reload_page")}
              homeLabel={location.pathname === "/" ? undefined : homeLabel ?? translate("nav.home")}
            >
              <Suspense fallback={<p role="status" aria-busy="true">{translate("shell.loading")}</p>}>
                <Outlet />
              </Suspense>
            </RouteRecovery>
          </main>
        </div>
      </div>
    </div>
  );
};
